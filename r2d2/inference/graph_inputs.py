"""Pack the small per-round graph inputs without intermediate index or mask tensors."""

import triton
import triton.language as tl


@triton.jit
def _second(
    toks,
    anc,
    prob,
    cuts,
    pos,
    prefix,
    dst_toks,
    dst_anc,
    dst_prob,
    dst_cuts,
    dst_pos,
    dst_prefix,
    tail,
    rows: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0)
    depth = row % 16
    branch = row // 16
    boundary = tl.load(cuts + branch)
    key = tl.arange(0, width)
    visible = (key // 16 == branch) & ((depth >= boundary) | (key % 16 < boundary))
    tl.store(tail + row * rows + key, visible, key < rows)
    tl.store(dst_pos + row, tl.load(pos + depth))
    if row < 16:
        tl.store(dst_toks + row, tl.load(toks + row))
        tl.store(dst_prob + row, tl.load(prob + row))
    if depth == 0:
        tl.store(dst_cuts + branch, boundary)
    if row == 0:
        tl.store(dst_anc, tl.load(anc))
        tl.store(dst_prefix, tl.load(prefix))


def stage_second(batch, tokens, anchor, prob, cuts, positions, prefix):
    d = batch.d
    _second[(batch.q,)](
        tokens,
        anchor,
        prob,
        cuts,
        positions,
        prefix,
        d.first_tokens,
        d.anchor,
        d.probability,
        batch.b,
        batch.pos,
        batch.prefix_device,
        batch.tail,
        batch.q,
        triton.next_power_of_2(batch.q),
    )


@triton.jit
def _tree(
    slot,
    prefix,
    branches,
    anc,
    scratch,
    dest,
    dst_slot,
    dst_prefix,
    dst_branches,
    dst_anc,
    dst_scratch,
    dst_dest,
    n: tl.constexpr,
):
    i = tl.arange(0, 128)
    tl.store(dst_branches + i, tl.load(branches + i, i < n, 0), i < n)
    tl.store(dst_scratch + i, tl.load(scratch + i, i < n + 1, 0), i < n + 1)
    tl.store(dst_dest + i, tl.load(dest + i, i < 17, 0), i < 17)
    tl.store(dst_slot, tl.load(slot))
    tl.store(dst_prefix, tl.load(prefix))
    tl.store(dst_anc, tl.load(anc))


def stage_tree(tree, slots, prefix, branches, anchor, scratch, dest):
    _tree[(1,)](
        slots,
        prefix,
        branches,
        anchor,
        scratch,
        dest,
        tree.slots,
        tree.prefix,
        tree.branches,
        tree.anchor,
        tree.scratch,
        tree.dest,
        branches.numel(),
    )
