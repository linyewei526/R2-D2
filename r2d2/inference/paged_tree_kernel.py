"""Exact depth-position tree attention for contiguous-per-slot BF16 target KV."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attn(
    Q,
    K,
    V,
    PAGES,
    PREFIX,
    TAIL,
    OUT,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    head = tl.program_id(0)
    r = tl.program_id(1) * M + tl.arange(0, M)
    i = tl.arange(0, D)
    n = tl.arange(0, N)
    p = tl.load(PREFIX).to(tl.int32)
    total = p + ROWS
    q = tl.load(Q + r[:, None] * QS + head * D + i[None, :], r[:, None] < ROWS, 0)
    num = tl.full((M, D), 0, tl.float32)
    den = tl.full((M,), 0, tl.float32)
    m = tl.full((M,), -1.0e20, tl.float32)
    for tile in range(tl.cdiv(total, N)):
        pos = tile * N + n
        slots = tl.load(PAGES + pos, pos < total, 0).to(tl.int64)
        address = slots[:, None] * KS + (head // (H // HK)) * D + i[None, :]
        k = tl.load(K + address)
        v = tl.load(V + address)
        rel = pos - p
        ancestors = tl.load(
            TAIL + r[:, None] * ROWS + rel[None, :],
            (r[:, None] < ROWS) & (rel[None, :] >= 0) & (pos[None, :] < total),
            0,
        )
        valid = (pos[None, :] < p) | ancestors
        logits = tl.where(valid, tl.dot(q, tl.trans(k)) * (SCALE * 1.4426950408889634), -1.0e20)
        new = tl.maximum(m, tl.max(logits, axis=1))
        weights = tl.where(valid, tl.exp2(logits - new[:, None]), 0.0)
        rescale = tl.exp2(m - new)
        den = den * rescale + tl.sum(weights, axis=1)
        num = num * rescale[:, None] + tl.dot(weights.to(tl.bfloat16), v)
        m = new
    tl.store(OUT + (r[:, None] * H + head) * D + i[None, :], num / den[:, None], r[:, None] < ROWS)


def attend(q, kb, vb, pages, prefix, tail, layer):
    h = layer.tp_q_head_num
    hk = layer.tp_k_head_num
    d = layer.head_dim
    q = q.reshape(-1, h, d)
    k = kb.view(-1, hk, d)
    v = vb.view_as(k)
    r = q.size(0)
    y = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    from . import SAMPLING

    m, tile, warps = 16, (64 if SAMPLING else 32), 4
    _attn[(h, triton.cdiv(r, m))](
        q,
        k,
        v,
        pages,
        prefix,
        tail,
        y,
        r,
        h,
        hk,
        d,
        q.stride(0),
        k.stride(0),
        layer.scaling,
        m,
        tile,
        num_warps=warps,
        num_stages=2,
    )
    return y.flatten(1)
