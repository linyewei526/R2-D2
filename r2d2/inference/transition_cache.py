"""Bounded on-device exact Markov bias rows shared by both drafters and successive requests."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pick(maxval, arg, active, out, N: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(active + row):
        i = tl.arange(0, W)
        j = tl.argmax(tl.load(maxval + row * N + i, i < N, float("-inf")), 0, tie_break_left=True)
        tl.store(out + row, tl.load(arg + row * N + j))


@triton.jit
def _lookup(
    ids, active, tags, slots, misses, any_miss, R: tl.constexpr, W: tl.constexpr, SIZE: tl.constexpr
):
    i = tl.arange(0, W)
    token = tl.load(ids + i, i < R, 0)
    slot = token % SIZE
    missing = tl.load(active + i, i < R, 0) & (tl.load(tags + slot) != token)
    tl.store(slots + i, slot, i < R)
    tl.store(misses + i, missing, i < R)
    tl.store(any_miss, tl.max(missing.to(tl.int32), 0) != 0)


@triton.jit
def _fill(
    ids,
    slots,
    misses,
    bias,
    values,
    tags,
    V: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0)
    tile = tl.program_id(1)
    if tl.load(misses + r):
        slot = tl.load(slots + r)
        i = tl.arange(0, W)
        # Only one writer can install a row for each hash slot in this wave.
        owner = tl.min(
            tl.where(tl.load(misses + i, i < R, 0) & (tl.load(slots + i, i < R, -1) == slot), i, R), 0
        )
        if owner == r:
            col = tile * B + tl.arange(0, B)
            tl.store(values + slot * V + col, tl.load(bias + r * V + col, col < V, 0), col < V)
            if tile == 0:
                tl.store(tags + slot, tl.load(ids + r))


@triton.jit
def _scan(
    base,
    values,
    scratch,
    slots,
    miss,
    active,
    mx,
    idx,
    den,
    V: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    READ_PROB: tl.constexpr,
):
    r = tl.program_id(0)
    g = tl.program_id(1)
    if tl.load(active + r):
        i = g * B + tl.arange(0, B)
        ptr = tl.where(tl.load(miss + r), scratch + r * V, values + tl.load(slots + r) * V)
        z = (
            (
                tl.load(base + r * V + i, i < V, 0).to(tl.float32)
                + tl.load(ptr + i, i < V, 0).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        val, j = tl.max(
            tl.where(i < V, z, -float("inf")),
            0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        tl.store(mx + r * N + g, val)
        tl.store(idx + r * N + g, g * B + j)
        if READ_PROB:
            tl.store(den + r * N + g, tl.sum(tl.where(i < V, tl.exp(z - val), 0.0), 0))


@triton.jit
def _pick_probability(
    mx,
    idx,
    den,
    active,
    out,
    prob,
    N: tl.constexpr,
    W: tl.constexpr,
    values=None,
    scratch=None,
    slots=None,
    miss=None,
    saved=None,
    V: tl.constexpr = 0,
    SAVE: tl.constexpr = False,
):
    row = tl.program_id(0)
    if tl.load(active + row):
        i = tl.arange(0, W)
        m = tl.load(mx + row * N + i, i < N, float("-inf"))
        winner = tl.argmax(m, 0, tie_break_left=True)
        z = tl.sum(tl.load(den + row * N + i, i < N, 0.0) * tl.exp(m - tl.max(m, 0)), 0)
        chosen = tl.load(idx + row * N + winner)
        tl.store(out + row, chosen)
        tl.store(prob + row, 1.0 / z)
        if SAVE:
            value = tl.where(tl.load(miss + row), scratch + row * V, values + tl.load(slots + row) * V)
            tl.store(saved + row, tl.load(value + chosen))


class TransitionCache:
    def __init__(self, head, rows):
        w = head.markov_w2.weight
        self.rows = rows
        self.tags = torch.full((rows,), -1, device=w.device, dtype=torch.long)
        self.values = torch.empty((rows, w.size(0)), device=w.device, dtype=w.dtype)
        self.single_active = torch.ones(1, device=w.device, dtype=torch.bool)

    def lookup(self, ids, active):
        slots = torch.empty_like(ids)
        misses = torch.empty_like(active)
        needed = torch.empty((), device=ids.device, dtype=torch.bool)
        _lookup[(1,)](
            ids,
            active,
            self.tags,
            slots,
            misses,
            needed,
            ids.numel(),
            triton.next_power_of_2(ids.numel()),
            self.rows,
        )
        return slots, misses, needed

    def prefetch(self, ids, head):
        active = torch.ones_like(ids, dtype=torch.bool)
        slots, miss, needed = self.lookup(ids, active)
        graph = (
            torch.cuda.CUDAGraph.get_currently_capturing_graph()
            if torch.cuda.is_current_stream_capturing()
            else None
        )
        if graph:
            graph.begin_capture_to_if_node(needed)
        bias = head.compute_step_bias(ids, None)
        v = self.values.size(1)
        _fill[(len(ids), triton.cdiv(v, 2048))](
            ids,
            slots,
            miss,
            bias,
            self.values,
            self.tags,
            v,
            len(ids),
            triton.next_power_of_2(len(ids)),
            2048,
        )
        if graph:
            graph.end_capture_to_conditional_node()

    def first(self, prev, head, return_row=True):
        slots, miss, need = self.lookup(prev, self.single_active)
        graph = (
            torch.cuda.CUDAGraph.get_currently_capturing_graph()
            if torch.cuda.is_current_stream_capturing()
            else None
        )
        if graph:
            graph.begin_capture_to_if_node(need)
        bias = head.compute_step_bias(prev, None)
        _fill[(1, triton.cdiv(self.values.size(1), 2048))](
            prev, slots, miss, bias, self.values, self.tags, self.values.size(1), 1, 1, 2048
        )
        if graph:
            graph.end_capture_to_conditional_node()
        return self.values.index_select(0, slots) if return_row else self.values


def greedy_wave(
    graph, head, cache, g, buf, prev, active, mx, ix, den, out, output_prob=None, saved=None
):
    rows, v = g.shape
    tiles = mx.size(1)
    read_prob = output_prob is not None
    slots, miss, need = cache.lookup(prev, active)
    if graph:
        graph.begin_capture_to_if_node(need)
    buf.copy_(head.compute_step_bias(prev, None))
    if graph:
        graph.end_capture_to_conditional_node()
    _scan[(rows, tiles)](
        g, cache.values, buf, slots, miss, active, mx, ix, den, v, tiles, 2048, read_prob
    )
    if read_prob:
        _pick_probability[(rows,)](
            mx,
            ix,
            den,
            active,
            out,
            output_prob,
            tiles,
            triton.next_power_of_2(tiles),
            cache.values,
            buf,
            slots,
            miss,
            saved,
            v,
            saved is not None,
        )
    else:
        _pick[(rows,)](mx, ix, active, out, tiles, triton.next_power_of_2(tiles))
    if graph:
        graph.begin_capture_to_if_node(need)
    _fill[(rows, tiles)](
        prev, slots, miss, buf, cache.values, cache.tags, v, rows, triton.next_power_of_2(rows), 2048
    )
    if graph:
        graph.end_capture_to_conditional_node()


def solve(base, d, cuts):
    graph = (
        torch.cuda.CUDAGraph.get_currently_capturing_graph()
        if torch.cuda.is_current_stream_capturing()
        else None
    )
    head = d.first.markov_head
    cache = d.first.first_bias.transitions
    k, span = base.shape[:2]
    rows = k * span
    g = base.reshape(rows, -1)
    v = g.size(1)
    tiles = triton.cdiv(v, 2048)
    dev = g.device
    first = d.first_tokens.expand(k, 16)
    positions = cuts[:, None] + torch.arange(span, device=dev)
    repair = positions < 16
    out = first.gather(1, positions.clamp_max(15))
    seed = torch.where(cuts > 0, d.first_tokens[0, (cuts - 1).clamp_min(0)], d.anchor.reshape(()))[
        :, None
    ]
    last = torch.full_like(out, -1)
    buf = torch.empty_like(g)
    mx = torch.empty((rows, tiles), device=dev)
    ix = torch.empty_like(mx, dtype=torch.int32)
    picked_bias = torch.empty((k, span), dtype=base.dtype, device=dev)
    output_prob = d.probability.expand(k, 16).gather(1, positions.clamp_max(15))
    den = torch.empty_like(mx)
    carry = torch.ones((), device=dev, dtype=torch.bool)
    for j in range(span):
        if graph and j:
            graph.begin_capture_to_if_node(carry)
        prev = torch.cat((seed, out[:, :-1]), 1).flatten()
        active = repair.flatten() & (prev != last.flatten())
        greedy_wave(
            graph,
            head,
            cache,
            g,
            buf,
            prev,
            active,
            mx,
            ix,
            den,
            out,
            output_prob,
            picked_bias,
        )
        last.copy_(prev.view(k, span))
        carry.copy_(((out[:, :-1] != last[:, 1:]) & repair[:, 1:]).any())
        if graph and j:
            graph.end_capture_to_conditional_node()
    offset = torch.arange(16, device=dev) - cuts[:, None]
    valid = (offset >= 0) & (offset < span)
    loc = offset.clamp(0, span - 1)
    out = torch.where(valid, out.gather(1, loc), first)
    output_prob = torch.where(valid, output_prob.gather(1, loc), d.probability.expand(k, 16))
    return out, output_prob, base, picked_bias
