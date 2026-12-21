"""One legal successor per unique prefix. Every leaf uses the same longest-match rule."""

import torch
from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp


class SharedVerifier:
    def __init__(self, first_logits, dev):
        self.first_logits = first_logits[:16]
        self.temperature = torch.ones((1, 1), device=dev)
        self.coins = torch.empty(16, device=dev)
        self.final = torch.empty(1, device=dev)
        self.partial = torch.empty(17, device=dev, dtype=torch.int32)

    def refresh(self):
        self.coins.uniform_()
        self.final.uniform_()

    def draw(self, sampler, logits, tree, branches):
        field = self.partial
        first_target = logits[:17]  # The complete First path is stored contiguously, anchor first.
        p = SoftmaxTemp.execute(logits=first_target, temperatures=self.temperature, rows_per_request=17)
        q = SoftmaxTemp.execute(
            logits=self.first_logits, temperatures=self.temperature, rows_per_request=16
        )
        from .native_residual import draw

        draw(p, q, branches[0], self.coins, self.final, field)
        from .reachable import eligible

        active = eligible(branches, self.partial, tree)
        field = sampler.draw(logits, tree.count, start=17, allowed=active)
        field[:17].copy_(self.partial)
        return field
