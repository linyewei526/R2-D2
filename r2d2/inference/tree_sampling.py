"""Full-vocabulary T=1 sampling for the shared-prefix Target graph."""

import torch
import triton
import triton.language as tl
from flashinfer.sampling import sampling_from_logits


@triton.jit
def _reduce_tiles(
    maxima,
    ids,
    live,
    out,
    tiles: tl.constexpr,
    block: tl.constexpr,
    skip_padding: tl.constexpr,
    start: tl.constexpr = 0,
    allowed=None,
    GATE: tl.constexpr = False,
):
    row = tl.program_id(0) + start
    active = (row < tl.load(live)) if skip_padding else True
    if GATE:
        active = active & tl.load(allowed + row)
    if active:
        x = tl.arange(0, block)
        scores = tl.load(maxima + row * tiles + x, x < tiles, -float("inf"))
        winner = tl.argmax(scores, 0)
        tl.store(out + row, tl.load(ids + row * tiles + winner))
    else:
        tl.store(out + row, 0)


class TreeSampler:
    def __init__(self, max_rows, device, seed=42):
        self.width = max_rows
        self.key = torch.tensor([(seed << 32) + 0x38000000], device=device, dtype=torch.int64)
        self.offset = torch.zeros_like(self.key)
        self.block = 2048
        self.workspace = {}

    def advance(self):
        self.key.add_(self.width)

    def draw(self, logits, live=None, start=0, allowed=None):
        rows, vocab = logits.shape
        if vocab % 4:
            return sampling_from_logits(logits, seed=self.key, offset=self.offset)
        if logits.stride() != (vocab, 1):
            raise ValueError("Expected contiguous Target logit rows")
        block = self.block
        tiles = triton.cdiv(vocab, block)
        if vocab not in self.workspace:
            shape = (self.width, tiles)
            maxima = torch.empty(shape, device=logits.device, dtype=torch.float32)
            other = torch.empty_like(maxima, dtype=torch.int32)
            out = torch.empty(self.width, device=logits.device, dtype=torch.int32)
            self.workspace[vocab] = maxima, other, out
        maxima, other, out = self.workspace[vocab]
        count = self.key if live is None else live
        skip = live is not None
        from .cuda_sampler import draw_tiles

        draw_tiles(logits, self.key, count, maxima, other, block, skip, start, allowed)
        if rows > start:
            _reduce_tiles[(rows - start,)](
                maxima,
                other,
                count,
                out,
                tiles,
                triton.next_power_of_2(tiles),
                skip,
                start,
                allowed,
                allowed is not None,
            )
        return out[:rows]
