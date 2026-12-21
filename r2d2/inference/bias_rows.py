"""Bounded exact cache for the frozen predecessor-only Markov projection.

Single-row and four-row GEMMs have distinct tables to preserve the original
kernel's rounding. All branch decisions and cache accesses stay on device.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(ids, tags, needed, L: tl.constexpr, SIZE: tl.constexpr):
    i = tl.arange(0, L)
    token = tl.load(ids + i)
    miss = tl.load(tags + token % SIZE) != token
    tl.store(needed, tl.max(miss.to(tl.int32), 0) != 0)


@triton.jit
def _install(
    ids, data, table, tags, L: tl.constexpr, SIZE: tl.constexpr, V: tl.constexpr, B: tl.constexpr
):
    r, tile = tl.program_id(0), tl.program_id(1)
    token = tl.load(ids + r)
    slot = token % SIZE
    lane = tl.arange(0, L)
    # Only the lowest lane writes each slot. Another colliding lane can
    # still read its freshly computed uncached row in _rows.
    owner = tl.min(tl.where(tl.load(ids + lane) % SIZE == slot, lane, L), 0)
    if owner == r:
        col = tile * B + tl.arange(0, B)
        tl.store(table + slot * V + col, tl.load(data + r * V + col, col < V, 0), col < V)
        if tile == 0:
            tl.store(tags + slot, token)


@triton.jit
def _rows(ids, table, tags, missdata, out, SIZE: tl.constexpr, V: tl.constexpr, B: tl.constexpr):
    r, tile = tl.program_id(0), tl.program_id(1)
    token = tl.load(ids + r)
    slot = token % SIZE
    ptr = tl.where(tl.load(tags + slot) == token, table + slot * V, missdata + r * V)
    col = tile * B + tl.arange(0, B)
    tl.store(out + r * V + col, tl.load(ptr + col, col < V, 0), col < V)


def install(head):
    if getattr(head, "_r2d2_cached", False):
        return
    if head.markov_head_type != "vanilla":
        raise ValueError("Exact predecessor cache requires VanillaMarkov")
    compute = head.compute_step_bias
    weight = head.markov_w2.weight
    vocab = weight.shape[0]
    tables = {}
    for lanes, rows in ((1, 320), (4, 192)):
        values = weight.new_empty((rows, vocab))
        tags = torch.full((rows,), -1, device=weight.device, dtype=torch.long)
        tables[lanes] = (values, tags)

    def cached(ids, hidden):
        lanes = ids.numel()
        if ids.ndim != 1 or lanes not in tables or not torch.cuda.is_current_stream_capturing():
            return compute(ids, hidden)
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        if graph is None:
            return compute(ids, hidden)
        table, tags = tables[lanes]
        needed = ids.new_empty((), dtype=torch.bool)
        _lookup[(1,)](ids, tags, needed, lanes, len(tags))
        graph.begin_capture_to_if_node(needed)
        raw = compute(ids, hidden)
        grid = (lanes, triton.cdiv(vocab, 1024))
        _install[grid](ids, raw, table, tags, lanes, len(tags), vocab, 1024)
        graph.end_capture_to_conditional_node()
        out = torch.empty_like(raw)
        _rows[grid](ids, table, tags, raw, out, len(tags), vocab, 1024)
        return out

    head.compute_step_bias = cached
    head._r2d2_cached = True
