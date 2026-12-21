"""Tiled native DSpark correction draws, with one shared successor at every First node."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weights(p, q, d, idx, mask, V: tl.constexpr):
    w = tl.load(p + d * V + idx, mask, 0.0)
    if d < 16:
        proposal = tl.load(q + d * V + idx, mask, 0.0)
        w = tl.maximum(w - tl.where(proposal == proposal, proposal, 0.0), 0.0)
    return w


@triton.jit
def _mass(p, q, tokens, coins, work, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    d, t = tl.program_id(0), tl.program_id(1)
    accept = 0
    if d < 16:
        tok = tl.load(tokens + d)
        accept = (tl.load(coins + d) * tl.load(q + d * V + tok) < tl.load(p + d * V + tok)).to(tl.int32)
    if accept == 0:
        idx = t * B + tl.arange(0, B)
        w = _weights(p, q, d, idx, idx < V, V)
        tl.store(work + d * N + t, tl.sum(w, 0))
        tl.store(work + (17 + d) * N + t, tl.max(tl.cumsum(w, 0), 0))


@triton.jit
def _draw(p, q, tokens, coins, final, work, field, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    d = tl.program_id(0)
    accept = 0
    token = 0
    if d < 16:
        token = tl.load(tokens + d).to(tl.int32)
        accept = (tl.load(coins + d) * tl.load(q + d * V + token) < tl.load(p + d * V + token)).to(
            tl.int32
        )
    if accept == 0:
        # Match the ascending FP32 block sums in native rejection sampling.
        total = 0.0
        for t in tl.static_range(N):
            total += tl.load(work + d * N + t)
        target = total * tl.load(final)
        prior = 0.0
        start = 0.0
        chosen = N - 1
        crossed = 0
        for t in tl.static_range(N):
            nxt = prior + tl.load(work + d * N + t)
            hit = (crossed == 0) & (target < prior + tl.load(work + (17 + d) * N + t))
            chosen = tl.where(hit, t, chosen)
            start = tl.where(hit, prior, start)
            crossed = tl.where(hit, 1, crossed)
            prior = nxt
        idx = chosen * B + tl.arange(0, B)
        w = _weights(p, q, d, idx, idx < V, V)
        valid = (start + tl.cumsum(w, 0) > target) & (idx < V) & (crossed != 0)
        token = tl.min(tl.where(valid, idx, V - 1), 0)
    tl.store(field + d, token)


def draw(p, q, tokens, coins, final, field):
    v = p.size(-1)
    n = triton.cdiv(v, 4096)
    workspace = torch.empty((34, n), device=p.device, dtype=torch.float32)
    _mass[(17, n)](p, q, tokens, coins, workspace, v, n, 4096)
    _draw[(17,)](p, q, tokens, coins, final, workspace, field, v, n, 4096)
