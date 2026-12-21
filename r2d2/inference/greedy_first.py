"""Greedy folded First sampler. Emit the full self-fed probability and reuse its exact bias row."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(
    base,
    bias,
    corrected,
    mx,
    ix,
    den,
    prev,
    V: tl.constexpr,
    B: tl.constexpr,
    CACHE: tl.constexpr,
):
    tile = tl.program_id(0)
    i = tile * B + tl.arange(0, B)
    a = tl.load(base + i, i < V, 0).to(tl.float32)
    if CACHE:
        bias += (tl.load(prev).to(tl.int64) % CACHE) * V
    b = tl.load(bias + i, i < V, 0)
    z = (a + b.to(tl.float32)).to(tl.bfloat16)
    tl.store(corrected + i, z, i < V)
    v = tl.where(i < V, z.to(tl.float32), float("-inf"))
    m, x = tl.max(v, 0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(mx + tile, m)
    tl.store(ix + tile, tile * B + x)
    tl.store(den + tile, tl.sum(tl.exp(v - m), 0))


@triton.jit
def _finish(
    mx,
    ix,
    den,
    prev,
    key,
    token,
    p,
    N: tl.constexpr,
    B: tl.constexpr,
    bias=None,
    saved=None,
    V: tl.constexpr = 0,
    CACHE: tl.constexpr = 0,
    SAVE: tl.constexpr = False,
):
    i = tl.arange(0, B)
    v = tl.load(mx + i, i < N, float("-inf"))
    j = tl.argmax(v, 0, tie_break_left=True)
    m = tl.max(v, 0)
    s = tl.sum(tl.load(den + i, i < N, 0) * tl.exp(v - m), 0)
    picked = tl.load(ix + j)
    tl.store(token, picked)
    tl.store(p, 1.0 / s)
    tl.store(key, tl.load(prev))
    if SAVE:
        if CACHE:
            bias += (tl.load(prev).to(tl.int64) % CACHE) * V
        tl.store(saved, tl.load(bias + picked))


def propose(sampler, hidden, ids):
    stock = sampler.stock
    model = stock.model
    base, tap = model.compute_base_logits(hidden)
    cache = model.first_bias
    v = base.shape[-1]
    n = triton.cdiv(v, 2048)
    mx = torch.empty(n, device=base.device)
    den = torch.empty_like(mx)
    ix = torch.empty(n, device=base.device, dtype=torch.int32)
    prev = ids.reshape(-1)[:1]
    guesses = torch.cat((prev, base[:-1].argmax(-1)))
    cache.transitions.prefetch(guesses, model.markov_head)
    for i in range(stock.gamma):
        bias = cache.transitions.first(prev, model.markov_head, return_row=False)
        _reduce[(n,)](
            base[i],
            bias,
            stock.corrected_out[i],
            mx,
            ix,
            den,
            prev,
            v,
            2048,
            cache.transitions.rows,
        )
        _finish[(1,)](
            mx,
            ix,
            den,
            prev,
            cache.keys[i : i + 1],
            stock.out[i : i + 1],
            sampler.probability[i : i + 1],
            n,
            triton.next_power_of_2(n),
            bias,
            sampler.selected_bias[i : i + 1] if sampler.crossview else None,
            v,
            cache.transitions.rows,
            sampler.crossview,
        )
        prev = stock.out[i : i + 1]
    if stock.confidence_out is not None:
        stock.confidence_out[:1].copy_(
            stock.confidence_fn(
                draft_hidden=hidden.view(1, 16, -1),
                anchor_tokens=ids.reshape(-1)[:1],
                draft_tokens=stock.out[:16].view(1, 16),
                confidence_tap=tap,
            )
        )
