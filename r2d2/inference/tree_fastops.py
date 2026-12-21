"""GPU primitives for the single-request BF16 tree verifier."""

import torch
import triton
import triton.language as tl


@triton.jit
def _commit(
    ptrs, source, dest, path, length, stride: tl.constexpr, width: tl.constexpr, tile: tl.constexpr
):
    layer = tl.program_id(0)
    row = tl.program_id(1)
    if row <= tl.load(length):
        ix = tl.program_id(2) * tile + tl.arange(0, tile)
        ptr = tl.load(ptrs + layer).to(tl.pointer_type(tl.bfloat16))
        src = tl.load(source + tl.load(path + row)).to(tl.int64)
        dst = tl.load(dest + row).to(tl.int64)
        tl.store(ptr + dst * stride + ix, tl.load(ptr + src * stride + ix, ix < width, 0), ix < width)


class CommitKV:
    def __init__(self, pool):
        bufs = list(pool.k_buffer) + list(pool.v_buffer)
        assert pool.page_size == 1
        example = bufs[0].view(-1, *bufs[0].shape[-2:])
        self.stride = example.stride(0)
        self.width = example.size(1) * example.size(2)
        assert all(
            v.is_contiguous() and v.dtype == torch.bfloat16 and v.shape == bufs[0].shape for v in bufs
        )
        self.ptrs = torch.tensor([b.data_ptr() for b in bufs], device=example.device, dtype=torch.int64)

    def __call__(self, src, dst, path, length):
        # Native allocator owns disjoint trial and destination rows for this replay.
        _commit[(len(self.ptrs), 17, triton.cdiv(self.width, 256))](
            self.ptrs, src, dst, path, length, self.stride, self.width, 256
        )


@triton.jit
def _qkvs(
    qkv,
    pos,
    slots,
    cos,
    qw,
    kw,
    qout,
    kc,
    vc,
    Q: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    CS: tl.constexpr,
    KS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    i = tl.arange(0, D)
    path = qkv + row * S + head * D
    raw = tl.load(path + i).to(tl.float32)
    weight = tl.load(qw + i) if head < Q else tl.load(kw + i)
    inverse = tl.rsqrt(tl.sum(raw * raw, axis=0) / D + EPS)
    norm = (raw * inverse * weight).to(tl.bfloat16).to(tl.float32)
    mate = tl.gather(norm, (i + D // 2) % D, 0)
    cs = cos + tl.load(pos + row).to(tl.int64) * CS
    rotated = norm * tl.load(cs + i % (D // 2)) + tl.where(i < D // 2, -mate, mate) * tl.load(
        cs + D // 2 + i % (D // 2)
    )
    if head < Q:
        tl.store(qout + (row * Q + head) * D + i, rotated)
    else:
        khead = head - Q
        slot = tl.load(slots + row).to(tl.int64)
        tl.store(kc + slot * KS + khead * D + i, rotated)
        tl.store(vc + slot * KS + khead * D + i, tl.load(path + K * D + i))


def fused_prepare(layer, positions, hidden, locations, pool):
    qkv, _ = layer.qkv_proj(hidden)
    d = layer.head_dim
    q = layer.num_heads
    k = layer.num_kv_heads
    cos = layer.rotary_emb.cos_sin_cache
    assert layer.rotary_emb.is_neox_style and cos.shape[-1] == d and d == 128
    kb, vb = pool.get_kv_buffer(layer.attn.layer_id)
    out = torch.empty((len(positions), q * d), device=qkv.device, dtype=qkv.dtype)
    _qkvs[(len(positions), q + k)](
        qkv,
        positions,
        locations,
        cos,
        layer.q_norm.weight,
        layer.k_norm.weight,
        out,
        kb,
        vb,
        q,
        k,
        d,
        qkv.stride(0),
        cos.stride(0),
        kb.view(-1, k, d).stride(0),
        layer.q_norm.variance_epsilon,
        num_warps=1,
    )
    return out, None, None
