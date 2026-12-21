"""Compact all equal complete prefixes of five length-16 token paths on device."""

import torch
import triton
import triton.language as tl


@triton.jit
def _index(
    rows,
    anchor,
    token,
    depth,
    owner_out,
    path,
    count,
    caps,
    probability,
    N: tl.constexpr,
    limits,
    witness,
):
    # Full First plus either seven or fifteen unique repair nodes.
    EXTRA_BPS: tl.constexpr = 150
    B: tl.constexpr = 8 if N <= 8 else 16
    br = tl.arange(0, B)[:, None]
    pos = tl.arange(0, 16)[None, :]
    val = tl.load(rows + br * 16 + pos, br < N, 0)
    parent = tl.broadcast_to(br, (B, 16))
    for j in tl.static_range(N):
        ref = tl.load(rows + j * 16 + pos)
        equal = tl.cumsum((val != ref).to(tl.int32), 1) == 0
        equal = equal & (pos < tl.load(limits + j))
        parent = tl.where(equal & (j < parent), j, parent)
    live = (br == parent) & (br < N)
    valid_offer = pos < tl.load(limits + br, br < N, 0)
    live = live & valid_offer
    # Smaller priority wins. Ancestors precede descendants; First always fits.
    own = tl.load(probability + br * 16 + pos, br < N, 0).to(tl.int32)
    priority = own
    for j in tl.static_range(1, N):
        shared = parent == tl.sum(tl.where(br == j, parent, 0), 0)[None, :]
        shared = shared & (pos < tl.load(limits + j))
        priority = tl.where(shared, tl.minimum(priority, tl.load(probability + j * 16 + pos)), priority)
    score = tl.where(live, tl.where(br == 0, pos - 16, priority) * (B * 16) + br * 16 + pos, 2000000000)
    ordered = tl.sort(tl.reshape(score, (B * 16,)), descending=False)
    # Nested sets contain the full First and respectively 7 or 15 native optional nodes.
    # Buy eight extra rows if predicted advancement grows faster than wall cost.
    idx = tl.arange(0, B * 16)
    first_group = (idx >= 16) & (idx < 23)
    second_group = (idx >= 23) & (idx < 31)
    # Compare real native nodes under every admissible reviewer. Forced First ranks are negative.
    addr = ordered % (B * 16)
    valid = (ordered >= 0) & (ordered < 2000000000)
    low = tl.full((), 1.0e30, tl.float32)
    high = tl.full((), -1.0e30, tl.float32)
    for j0 in tl.static_range(N):
        z = witness + j0 * N * 16
        value = tl.load(z + addr, valid & (first_group | second_group), 0.0)
        base = (
            1.0
            + tl.sum(tl.load(z + tl.arange(0, 16)), 0)
            + tl.sum(tl.where(first_group, value, 0.0), 0)
        )
        lift = tl.sum(tl.where(second_group, value, 0.0), 0)
        net = lift - base * (EXTRA_BPS / 10000.0)
        low = tl.minimum(low, net)
        high = tl.maximum(high, net)
    buy = tl.maximum(0.0, high) > tl.maximum(0.0, -low)
    cap = tl.where(buy, 32, 24)
    last = tl.sum(tl.where(idx == cap - 2, ordered, 0), 0)
    live = live & (score <= last)
    owners = tl.reshape(parent * 16 + pos, (B * 16,))
    submitted = tl.reshape(tl.gather(tl.reshape(live.to(tl.int32), (B * 16,)), owners, 0), (B, 16))
    submitted = tl.where(valid_offer, submitted, 0)
    tl.store(caps + tl.arange(0, B), tl.sum(submitted, 1), tl.arange(0, B) < N)
    ranks = tl.cumsum(tl.reshape(live.to(tl.int32), (B * 16,)), 0)
    address = tl.reshape(parent * 16 + pos, (B * 16,))
    idx = tl.reshape(tl.gather(ranks, address, 0), (B, 16))
    idx = tl.where(submitted != 0, idx, 0)
    tl.store(path + br * 17 + pos + 1, idx, br < N)
    tl.store(path + br * 17, 0, br < N)
    tl.store(token + idx, val, live)
    tl.store(depth + idx, pos + 1, live)
    tl.store(owner_out + idx, br, live)
    tl.store(token, tl.load(anchor))
    tl.store(depth, 0)
    tl.store(owner_out, 0)
    tl.store(count, tl.sum(tl.reshape(live.to(tl.int32), (B * 16,)), 0) + 1)


class PrefixTree:
    def __init__(self, device, branches):
        size = 1 + 16 * branches
        self.tokens = torch.zeros(size, dtype=torch.long, device=device)
        self.depth = torch.zeros_like(self.tokens)
        self.owner = torch.zeros_like(self.tokens)
        self.paths = torch.empty((branches, 17), dtype=torch.long, device=device)
        self.caps = torch.full((branches,), 16, device=device, dtype=torch.long)
        self.count = torch.empty(1, dtype=torch.int32, device=device)
