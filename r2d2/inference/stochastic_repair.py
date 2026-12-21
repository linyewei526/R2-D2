"""Independent T=1 repair proposals conditional on the actual sampled First prefix."""

import torch

from .vocab_ops import reduce_vocab


def sample_suffixes(base, decoder, cuts):
    lanes, span, vocab = base.shape
    device = base.device
    first = decoder.first_tokens.expand(lanes, 16)
    lane = torch.arange(lanes, device=device)
    before = (cuts - 1).clamp_min(0)
    prev = torch.where(cuts > 0, first[lane, before], decoder.anchor)
    noise = torch.empty((lanes, vocab), device=device, dtype=torch.float32)
    tokens, probabilities, biases = [], [], []
    for step in range(span):
        pos = cuts + step
        at = pos.clamp_max(15)
        bias = decoder.first.markov_head.compute_step_bias(prev, None)
        sampled, prob, selected_bias = reduce_vocab(
            base[:, step], bias=bias, noise=noise.exponential_(), probability=True
        )
        active = (pos >= cuts) & (pos < 16)
        prev = torch.where(active, sampled, first[lane, at])
        tokens.append(prev)
        probabilities.append(prob)
        biases.append(selected_bias)
    sampled = torch.stack(tokens, 1)
    relative = torch.arange(16, device=device) - cuts[:, None]
    active = (relative >= 0) & (relative < span)
    gather = relative.clamp(0, span - 1)
    out = torch.where(active, sampled.gather(1, gather), first)
    probability = torch.where(
        active, torch.stack(probabilities, 1).gather(1, gather), decoder.probability.expand_as(first)
    )
    return out, probability, base, torch.stack(biases, 1)
