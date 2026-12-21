"""Skip off-spine draws on branches already excluded by the shared First successor field."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask(branches, first_field, owner, depth, live, mask, N: tl.constexpr):
    branch = tl.arange(0, 8)[:, None]
    pos = tl.arange(0, 16)[None, :]
    token = tl.load(branches + branch * 16 + pos, branch < N, 0)
    first = tl.load(branches + pos)
    change = tl.min(tl.where(token != first, pos, 16), 1)
    successive = tl.load(first_field + pos)
    exit_at = tl.min(tl.where(successive != first, pos, 16), 1)
    choose = tl.load(first_field + exit_at)
    proposal = tl.sum(tl.where(pos == exit_at[:, None], token, 0), 1)
    possible = (change == exit_at) & (exit_at < 16) & (proposal == choose) & (tl.arange(0, 8) < N)
    row = tl.arange(0, 128)
    valid = row < tl.load(live)
    rank = tl.load(owner + row, valid, 0).to(tl.int32)
    tl.store(mask + row, valid & (row >= 17) & tl.gather(possible.to(tl.int32), rank, 0).to(tl.int1))


def eligible(branches, first_field, tree):
    buf = torch.empty(128, dtype=torch.bool, device=branches.device)
    _mask[(1,)](branches, first_field, tree.owner, tree.depth, tree.count, buf, branches.size(0))
    return buf
