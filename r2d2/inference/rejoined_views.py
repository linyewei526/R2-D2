"""Reuse exact Markov probabilities after two native repair paths meet at the same predecessor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _probabilities(
    paths,
    cuts,
    limits,
    first_z,
    first_p,
    first_bias,
    base,
    bias,
    second_p,
    votes,
    VOCAB: tl.constexpr,
    SPAN: tl.constexpr,
    K: tl.constexpr,
    COMPACT: tl.constexpr,
    REJOIN: tl.constexpr,
):
    dest = tl.program_id(0)
    view = tl.program_id(1)
    i = tl.arange(0, 16)
    token = tl.load(paths + dest * 16 + i)
    first = tl.load(paths + i)
    previous = tl.maximum(i - 1, 0)
    same_prev = (i == 0) | (
        tl.load(paths + 16 * dest + previous) == tl.load(paths + 16 * view + previous)
    )
    chosen = tl.load(paths + 16 * view + i)
    diff = (chosen != token).to(tl.int32)
    same_prefix = tl.cumsum(diff, 0) - diff == 0
    if view == 0:
        valid = same_prev if REJOIN else same_prefix
        z = tl.load(first_z + i * VOCAB + token).to(tl.float32)
        maximum = tl.load(first_z + i * VOCAB + first).to(tl.float32)
        p = tl.load(first_p + i)
    else:
        cut = tl.load(cuts + view - 1)
        end = tl.load(limits + view - 1)
        first_change = tl.min(tl.where(first != token, i, 16), 0)
        valid = (
            ((same_prev & (first_change >= cut)) if REJOIN else same_prefix) & (i >= cut) & (i < end)
        )
        idx = tl.maximum(0, tl.minimum(SPAN - 1, i - cut)) if COMPACT else i
        offset = (view - 1) * SPAN + idx
        # The originating lane already evaluated M[predecessor,token]. All valid views share that predecessor.
        picked_bias = tl.load(first_bias + i)
        if dest > 0:
            own_cut = tl.load(cuts + dest - 1)
            own_end = tl.load(limits + dest - 1)
            own_idx = tl.maximum(0, tl.minimum(SPAN - 1, i - own_cut)) if COMPACT else i
            picked_bias = tl.where(
                (i >= own_cut) & (i < own_end), tl.load(bias + (dest - 1) * SPAN + own_idx), picked_bias
            )
        z = (
            (tl.load(base + offset * VOCAB + token).to(tl.float32) + picked_bias.to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        maximum = (
            (
                tl.load(base + offset * VOCAB + chosen).to(tl.float32)
                + tl.load(bias + offset).to(tl.float32)
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        p = tl.load(second_p + (view - 1) * 16 + i)
    probability = tl.exp(tl.minimum(0.0, tl.log(p) + z - maximum))
    tl.store(votes + (dest * (K + 1) + view) * 16 + i, tl.where(valid, probability, -1.0))


@triton.jit
def _mix(votes, priorities, K: tl.constexpr, WIDTH: tl.constexpr):
    dest = tl.program_id(0)
    view = tl.arange(0, WIDTH)[:, None]
    i = tl.arange(0, 16)[None, :]
    pred = tl.load(votes + (dest * (K + 1) + view) * 16 + i, view <= K, -1.0)
    valid = pred >= 0.0
    count = tl.maximum(1, tl.sum(valid.to(tl.int32), 0))
    pool = tl.maximum(1.0e-12, tl.minimum(1.0, tl.sum(tl.where(valid, pred, 0.0), 0) / count))
    # Average full prefix likelihoods, filling unavailable votes with the shared conditional.
    q = tl.maximum(1.0e-12, tl.minimum(1.0, tl.where(valid, pred, pool[None, :])))
    terms = tl.cumsum(tl.log2(q), 1)
    peak = tl.max(tl.where(view <= K, terms, -1.0e20), 0)
    total = tl.sum(tl.where(view <= K, tl.exp2(terms - peak[None, :]), 0.0), 0)
    bits = -(peak + tl.log2(total / (K + 1)))
    t = tl.arange(0, 16)
    tl.store(priorities + dest * 16 + t, (tl.maximum(0.0, bits) * 1024.0).to(tl.int32))


def score(
    paths,
    cuts,
    limits,
    first_logits,
    firstp,
    first_bias,
    base,
    bias,
    secondp,
):
    lanes = len(paths)
    votes = torch.empty((lanes, lanes, 16), device=paths.device, dtype=torch.float32)
    priority = torch.empty_like(paths, dtype=torch.int32)
    _probabilities[(lanes, lanes)](
        paths,
        cuts,
        limits,
        first_logits,
        firstp,
        first_bias,
        base,
        bias,
        secondp,
        votes,
        base.size(-1),
        base.size(1),
        lanes - 1,
        True,
        True,
    )
    _mix[(lanes,)](votes, priority, lanes - 1, triton.next_power_of_2(lanes))
    return priority, votes
