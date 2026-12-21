"""Parallel reductions over disjoint paged KV tiles; visibility uses full prefix plus true tree ancestors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _history(
    q,
    k,
    v,
    pages,
    prefix,
    tail,
    result,
    numer,
    stats,
    rows: tl.constexpr,
    h: tl.constexpr,
    hk: tl.constexpr,
    d: tl.constexpr,
    qs: tl.constexpr,
    ks: tl.constexpr,
    scale: tl.constexpr,
    m: tl.constexpr,
    n: tl.constexpr,
    splits: tl.constexpr,
):
    head = tl.program_id(0)
    r = tl.program_id(1) * m + tl.arange(0, m)
    split = tl.program_id(2)
    i = tl.arange(0, d)
    j = tl.arange(0, n)
    p = tl.load(prefix).to(tl.int32)
    tiles = tl.cdiv(p + rows, n)
    start = tiles * split // splits
    stop = tiles * (split + 1) // splits
    hist = tl.minimum(stop, p // n)
    query = tl.load(q + r[:, None] * qs + head * d + i[None, :], r[:, None] < rows, 0)
    accum = tl.full((m, d), 0.0, tl.float32)
    den = tl.full((m,), 0.0, tl.float32)
    mx = tl.full((m,), -1.0e20, tl.float32)
    for tile in range(start, hist):
        src = tl.load(pages + tile * n + j).to(tl.int64) * ks + (head // (h // hk)) * d
        key = tl.load(k + src[:, None] + i[None, :])
        val = tl.load(v + src[:, None] + i[None, :])
        a = tl.dot(query, tl.trans(key)) * (scale * 1.4426950408889634)
        m1 = tl.maximum(mx, tl.max(a, 1))
        pv = tl.exp2(a - m1[:, None])
        adjust = tl.exp2(mx - m1)
        accum = accum * adjust[:, None] + tl.dot(pv.to(tl.bfloat16), val)
        den = den * adjust + tl.sum(pv, 1)
        mx = m1
    for tile in range(tl.maximum(start, hist), stop):
        pos = tile * n + j
        slot = tl.load(pages + pos, pos < p + rows, 0).to(tl.int64)
        src = slot * ks + (head // (h // hk)) * d
        key = tl.load(k + src[:, None] + i[None, :])
        val = tl.load(v + src[:, None] + i[None, :])
        rel = pos - p
        vis = tl.load(
            tail + r[:, None] * rows + rel[None, :],
            (r[:, None] < rows) & (rel[None, :] >= 0) & (rel[None, :] < rows),
            0,
        )
        valid = (pos[None, :] < p) | vis
        a = tl.where(valid, tl.dot(query, tl.trans(key)) * (scale * 1.4426950408889634), -1.0e20)
        m1 = tl.maximum(mx, tl.max(a, 1))
        pv = tl.where(valid, tl.exp2(a - m1[:, None]), 0.0)
        adjust = tl.exp2(mx - m1)
        accum = accum * adjust[:, None] + tl.dot(pv.to(tl.bfloat16), val)
        den = den * adjust + tl.sum(pv, 1)
        mx = m1
    ix = (r * h + head) * d
    if splits == 1:
        tl.store(result + ix[:, None] + i[None, :], accum / den[:, None], r[:, None] < rows)
    else:
        ix = (r * h + head) * splits + split
        tl.store(numer + ix[:, None] * d + i[None, :], accum, r[:, None] < rows)
        tl.store(stats + ix * 2, mx, r < rows)
        tl.store(stats + ix * 2 + 1, den, r < rows)


@triton.jit
def _merge(numer, stats, out, d: tl.constexpr, splits: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, splits)
    ix = row * splits + x
    mx = tl.load(stats + 2 * ix)
    denom = tl.load(stats + 2 * ix + 1)
    a = tl.exp2(mx - tl.max(mx, 0))
    den = tl.sum(denom * a, 0)
    col = tl.arange(0, d)
    v = tl.load(numer + ix[:, None] * d + col[None, :])
    tl.store(out + row * d + col, tl.sum(v * a[:, None], 0) / den)


def run(q, k, v, pages, prefix, tail, scale, n, splits):
    rows, h, d = q.shape
    hk = k.size(1)
    out = torch.empty_like(q)
    if splits > 1:
        numer = torch.empty((rows, h, splits, d), device=q.device, dtype=torch.float32)
        stats = torch.empty((rows, h, splits, 2), device=q.device, dtype=torch.float32)
    else:
        numer = stats = out
    _history[(h, triton.cdiv(rows, 16), splits)](
        q,
        k,
        v,
        pages,
        prefix,
        tail,
        out,
        numer,
        stats,
        rows,
        h,
        hk,
        d,
        q.stride(0),
        k.stride(0),
        scale,
        16,
        n,
        splits,
        num_warps=4,
        num_stages=2,
    )
    if splits > 1:
        _merge[(rows * h,)](numer, stats, out, d, splits)
    return out
