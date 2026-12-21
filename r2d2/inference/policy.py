"""Use the complete self-fed First proposal for both fusion and cut selection."""

import torch

from . import SAMPLING
from .covariance_cuts import CovarianceCuts


class CompleteFirstSampler:
    def __init__(self, stock):
        self.stock = stock
        self.crossview = True
        if not stock.folded_sampling or stock.corrected_out is None or stock.gamma != 16:
            raise ValueError("Expected a folded 16-token DSpark proposal")
        if SAMPLING:
            from .bias_rows import install

            install(stock.markov_head)
        else:
            from .first_bias import FirstBias

            stock.model.first_bias = FirstBias(stock.markov_head, stock.gamma)
        device = stock.out.device
        self.selector = CovarianceCuts(device, 16)
        self.selected_bias = torch.empty(16, device=device, dtype=torch.bfloat16)
        self.probability = torch.empty(16, device=device)
        self.boundary = torch.empty(4, device=device, dtype=torch.long)

    def __getattr__(self, key):
        return getattr(self.stock, key)

    def __call__(self, hidden, ids):
        if hidden.shape[0] != 16:
            return self.stock(hidden, ids)
        if SAMPLING:
            from .vocab_ops import fused_first as propose
        else:
            from .greedy_first import propose
        propose(self, hidden, ids)
        self.selector.choose(self.probability, self.boundary)
