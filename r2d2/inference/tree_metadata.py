"""Live page lists and first-inclusive longest-prefix selection for one CUDA tree."""

import triton
import triton.language as tl


@triton.jit
def _pages(
    table, slot, locations, count, pages, stride: tl.constexpr, Q: tl.constexpr, B: tl.constexpr
):
    block = tl.program_id(0)
    n = tl.load(count).to(tl.int32)
    if block * B < n + Q:
        i = block * B + tl.arange(0, B)
        history = tl.load(table + tl.load(slot).to(tl.int64) * stride + i, i < n, 0)
        current = tl.load(locations + i - n, (i >= n) & (i < n + Q), 0)
        tl.store(pages + i, tl.where(i < n, history, current), i < n + Q)


def stage_pages(table, slot, locations, count, pages):
    q = locations.numel()
    _pages[(triton.cdiv(table.shape[1] + q, 128),)](
        table, slot, locations, count, pages, table.stride(0), q, 128
    )


@triton.jit
def select(
    prediction,
    paths,
    branches,
    counts,
    winner,
    correct,
    bonus,
    selected,
    choice,
    caps,
    N: tl.constexpr,
    CLIPPED: tl.constexpr = False,
):
    W: tl.constexpr = 8 if N <= 8 else 16
    branch = tl.arange(0, W)
    i = tl.arange(0, 16)
    parent = tl.load(paths + branch[:, None] * 17 + i[None, :], branch[:, None] < N, 0)
    proposed = tl.load(branches + branch[:, None] * 16 + i[None, :], branch[:, None] < N, 0)
    matched = proposed == tl.load(prediction + parent)
    lengths = tl.min(tl.where(matched, 16, i[None, :]), 1)
    if CLIPPED:
        lengths = tl.minimum(lengths, tl.load(caps + branch, branch < N, 0))
    lengths = tl.where(branch < N, lengths, -1)
    longest = tl.max(lengths, 0)
    rank = tl.min(tl.where(lengths == longest, branch, W), 0)
    tl.store(counts + branch, lengths, branch < N)
    tl.store(winner, rank)
    tl.store(correct, longest)
    tl.store(bonus, tl.load(prediction + tl.load(paths + rank * 17 + longest)))
    tl.store(selected + i, tl.load(branches + rank * 16 + i))
    j = tl.arange(0, 32)
    tl.store(choice + j, tl.load(paths + rank * 17 + j, j < 17, 0), j < 17)
