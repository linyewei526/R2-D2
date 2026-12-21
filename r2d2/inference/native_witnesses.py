"""Retain each frozen reviewer's whole-prefix probability on the offered native repair tree."""

import triton
import triton.language as tl


@triton.jit
def _prefix(votes, out, N: tl.constexpr, B: tl.constexpr):
    dest = tl.program_id(0)
    j = tl.arange(0, B)[:, None]
    i = tl.arange(0, 16)[None, :]
    p = tl.load(votes + (dest * N + j) * 16 + i, j < N, -1.0).to(tl.float32)
    live = p >= 0.0
    mu = tl.sum(tl.where(live, p, 0.0), 0) / tl.maximum(1, tl.sum(live.to(tl.int32), 0))
    edge = tl.maximum(1.0e-12, tl.minimum(1.0, tl.where(live, p, mu[None, :])))
    pr = tl.exp2(tl.cumsum(tl.log2(edge), 1))
    tl.store(out + (j * N + dest) * 16 + i, pr, j < N)


def stage(votes, out):
    n = votes.shape[0]
    _prefix[(n,)](votes, out, n, triton.next_power_of_2(n))
