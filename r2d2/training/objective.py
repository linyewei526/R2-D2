"""Online teacher capture, self-fed First proposals, and the two supervised objectives."""

import torch
from torch.nn import functional as F

from .model import LAYERS, MASK, WIDTH, attention_mask, rope


def sample_cuts(k):
    """Uniform integers in [1,k] for k>0. A failure at the first position forces zero."""
    return torch.where(k > 0, (torch.rand_like(k, dtype=torch.float) * k).long() + 1, 0)


def prefix_length(ids, labels, valid):
    return ((ids == labels) & valid).long().cumprod(-1).sum(-1)


def weighted_objective(logits, teacher, labels, weights, confidence=None):
    # The confidence target is the overlap of teacher and proposal distributions.
    z = logits.float()
    l1 = (z.softmax(-1) - teacher.detach().float().softmax(-1)).abs().sum(-1)
    ce = F.cross_entropy(z.flatten(0, 1), labels.flatten(), reduction="none").view_as(weights)
    loss = 0.1 * ce + 0.9 * l1
    if confidence is not None:
        acceptance = (1 - 0.5 * l1.detach()).clamp(0, 1)
        loss = loss + F.binary_cross_entropy_with_logits(
            confidence.float(), acceptance, reduction="none"
        )
    return (loss * weights).sum()


@torch.no_grad()
def capture(target, ids):
    result = target.model(ids[None], output_hidden_states=True, use_cache=False)
    return torch.cat([result.hidden_states[i + 1][0] for i in LAYERS], -1), result.last_hidden_state[0]


def backward_record(target, first, second, record, args, device):
    ids, supervised = record
    anchors = torch.where(supervised[:-1] & supervised[1:])[0]
    anchors = anchors[torch.randperm(len(anchors))[: args.anchors]].sort().values.to(device)
    ids, supervised = ids.to(device), supervised.to(device)
    features, teacher = capture(target, ids)
    stats = torch.zeros(4, device=device)
    offset = torch.arange(WIDTH, device=device)
    for a in anchors.split(args.chunk):
        positions = a[:, None] + offset
        previous = ids[positions.clamp_max(len(ids) - 1)]
        label_idx = (positions + 1).clamp_max(len(ids) - 1)
        valid = (supervised[label_idx] & (positions + 1 < len(ids))).long().cumprod(-1).bool()
        labels = ids[label_idx]
        seed = ids[a]
        noise = torch.full_like(positions, MASK)
        noise[:, 0] = seed
        condition = target.model.embed_tokens(noise)
        angles = rope(torch.cat((torch.arange(len(ids), device=device), positions.flatten())), 128, 1e6)
        mask = attention_mask(a, len(ids), torch.zeros_like(valid), torch.ones_like(valid))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, ctx = first(condition, features, angles, mask)
            confidence = None
            shift = torch.zeros_like(a)
            if second is None:
                embedding = first.markov_head.markov_w1(previous)
                confidence = first.confidence_head.proj(
                    torch.cat((h, embedding.to(h.dtype)), -1)
                ).squeeze(-1)
            else:
                tokens, p = first.propose(target.lm_head, h, seed)
                k = prefix_length(tokens, labels, valid)
                shift = sample_cuts(k)
                fixed = offset < shift[:, None]
                condition = target.model.embed_tokens(torch.where(fixed, tokens, MASK))
                mask = attention_mask(a, len(ids), fixed, valid)
                h = second(h, p, condition, fixed, ctx, angles, mask)
                valid_loss = valid & (~fixed)
                with torch.no_grad():
                    # Quality only. No gradients through the self-fed Markov chain.
                    base = target.lm_head(h)
                    prev = seed
                    repaired = []
                    for i, row in enumerate(base.unbind(1)):
                        z = row + first.markov_head.markov_w2(first.markov_head.markov_w1(prev))
                        prev = torch.where(fixed[:, i], tokens[:, i], z.argmax(-1))
                        repaired.append(prev)
                    stats[2] += (prefix_length(torch.stack(repaired, 1), labels, valid) - k).sum()
                    stats[3] += len(a)
            logits = first.logits(target.lm_head, h, previous)
            target_logits = target.lm_head(teacher[positions.clamp_max(len(ids) - 1)])
            weights = torch.exp((shift[:, None] - offset).float() / 4.0) * (
                valid if second is None else valid_loss
            )
            loss = weighted_objective(logits, target_logits, labels, weights, confidence)
        loss.backward()
        stats[0] += loss.detach()
        stats[1] += weights.sum()
    return stats
