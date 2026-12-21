"""Full-vocabulary reductions for the two T=1 draft samplers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tiles(
    base,
    bias,
    noise,
    parts,
    keys,
    indices,
    mass,
    V: tl.constexpr,
    STRIDE: tl.constexpr,
    N: tl.constexpr,
    MIX: tl.constexpr,
    PROB: tl.constexpr,
    B: tl.constexpr,
    corrected,
    greedy,
    FIRST: tl.constexpr,
):
    r = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * B + tl.arange(0, B)
    z = tl.load(base + r * STRIDE + col, col < V, 0.0).to(tl.float32)
    if MIX:
        bv = tl.load(bias + r * V + col, col < V, 0.0).to(tl.float32)
        z = (z + bv).to(tl.bfloat16).to(tl.float32)
    if FIRST:
        tl.store(corrected + col, z, col < V)
    z = tl.where(col < V, z, -float("inf"))
    m = tl.max(z, 0)
    exp = tl.exp(z - m)
    i = r * N + tile
    tl.store(parts + i, m)
    if PROB:
        tl.store(mass + i, tl.sum(exp, 0))
    if MIX:
        denom = tl.load(noise + r * V + col, col < V, 1.0)
        if FIRST:
            denom = tl.where(tl.load(greedy), 1.0, denom)
        score = tl.where(col < V, exp / denom, -1.0)
        peak = tl.max(score, 0)
        tl.store(keys + i, peak)
        tl.store(indices + i, tl.min(tl.where(score == peak, col, 2147483647), 0))


@triton.jit
def _finish(
    base,
    bias,
    parts,
    keys,
    indices,
    mass,
    token,
    prob,
    bvalue,
    V: tl.constexpr,
    STRIDE: tl.constexpr,
    N: tl.constexpr,
    MIX: tl.constexpr,
    PROB: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0)
    col = tl.arange(0, B)
    i = r * N + col
    mx = tl.load(parts + i, col < N, -float("inf"))
    hi = tl.max(mx, 0)
    scale = tl.exp(mx - hi)
    if MIX:
        score = tl.where(col < N, scale * tl.load(keys + i, col < N, -1.0), -1.0)
        candidates = tl.load(indices + i, col < N, 2147483647)
        pick = tl.min(tl.where(score == tl.max(score, 0), candidates, 2147483647), 0)
        pick = tl.where(pick == 2147483647, 0, pick)
        tl.store(token + r, pick)
    else:
        pick = tl.load(token + r)
    if PROB:
        den = tl.sum(scale * tl.load(mass + i, col < N, 0.0), 0)
        z = tl.load(base + r * STRIDE + pick).to(tl.float32)
        if MIX:
            b = tl.load(bias + r * V + pick)
            tl.store(bvalue + r, b)
            z = (z + b.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(prob + r, tl.exp(z - hi) / den)


def reduce_vocab(base, tokens=None, bias=None, noise=None, probability=True, first_outputs=None):
    rows, v = base.shape
    mix = bias is not None
    n = triton.cdiv(v, 1024)
    opts = dict(device=base.device)
    parts = torch.empty((rows, n), dtype=torch.float32, **opts)
    keys = torch.empty_like(parts) if mix else parts
    indices = torch.empty_like(parts, dtype=torch.int32) if mix else parts
    mass = torch.empty_like(parts) if probability else parts
    if first_outputs is not None:
        token, p, saved, corrected, greedy = first_outputs
    else:
        token = torch.empty(rows, dtype=torch.long, **opts) if mix else tokens
        p = torch.empty(rows, dtype=torch.float32, **opts) if probability else parts
        saved = torch.empty(rows, dtype=base.dtype, **opts) if probability and mix else parts
        corrected = greedy = parts
    _tiles[(rows, n)](
        base,
        bias if mix else base,
        noise if mix else base,
        parts,
        keys,
        indices,
        mass,
        v,
        base.stride(0),
        n,
        mix,
        probability,
        1024,
        corrected,
        greedy,
        first_outputs is not None,
    )
    _finish[(rows,)](
        base,
        bias if mix else base,
        parts,
        keys,
        indices,
        mass,
        token,
        p,
        saved,
        v,
        base.stride(0),
        n,
        mix,
        probability,
        triton.next_power_of_2(n),
    )
    return token, p, saved


def fused_first(wrapper, hidden, ids):
    # R2-D2 stages full-vocabulary T=1. The native server health probe is greedy.
    stock = wrapper.stock
    base, tap = stock.model.compute_base_logits(hidden)
    prev = ids.flatten()[:1]
    gamma = stock.gamma
    selected = getattr(wrapper, "selected_bias", None)
    if selected is None:
        selected = base.new_empty(gamma)
    for i in range(gamma):
        bias = stock.markov_head.compute_step_bias(prev, None)
        token = stock.out[i : i + 1]
        noise = stock.exp_noise[:1].exponential_()
        reduce_vocab(
            base[i : i + 1],
            bias=bias,
            noise=noise,
            first_outputs=(
                token,
                wrapper.probability[i : i + 1],
                selected[i : i + 1],
                stock.corrected_out[i],
                stock.greedy_mask,
            ),
        )
        prev = token
    if stock.confidence_out is not None:
        stock.confidence_out[:1].copy_(
            stock.confidence_fn(
                draft_hidden=hidden.view(1, gamma, -1),
                anchor_tokens=ids.flatten()[:1],
                draft_tokens=stock.out[:gamma].view(1, gamma),
                confidence_tap=tap,
            )
        )
