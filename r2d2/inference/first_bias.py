"""Reuse exact batch-one bias rows produced by the current First proposal."""

import torch


class FirstBias:
    """Bounded shared cache for exact predecessor-only Markov transitions."""

    def __init__(self, head, width):
        from .transition_cache import TransitionCache

        if head.markov_head_type != "vanilla":
            raise ValueError("Only the vanilla Markov head is supported")
        self.transitions = TransitionCache(head, 512)
        weight = head.markov_w2.weight
        self.keys = torch.empty(width, device=weight.device, dtype=torch.long)
