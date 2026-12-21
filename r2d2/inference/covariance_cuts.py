"""Select genuine repair masks by variance reduction for the current round's mean over cuts."""

from itertools import combinations

import torch
import triton
import triton.language as tl


@triton.jit
def _units(prob, prior, coords, hazard, kmean, order, L: tl.constexpr):
    i = tl.arange(0, 16)
    p = tl.load(prob + i).to(tl.float64)
    prev = tl.where(i > 0, tl.load(prob + tl.maximum(0, i - 1)).to(tl.float64), 1.0)
    h = tl.cumprod(prev, 0) * (1.0 - p)
    tail = tl.cumsum(tl.where(i > 0, h / tl.maximum(1, i), 0.0), 0, reverse=True)
    w = tl.where(i == 0, h, tail)
    den = tl.sum(tl.where(i < L, w, 0.0), 0)
    w = tl.where(i < L, tl.where(den > 0.0, w / tl.maximum(den, 1.0e-30), 1.0 / L), 0.0)
    z = tl.cumsum(tl.log2(tl.maximum(1.0e-30, prev)), 0)
    first = tl.argmax(tl.where(i < 8, h, -1.0), 0, tie_break_left=True)
    second = tl.argmax(tl.where((i < 8) & (i != first), h, -1.0), 0, tie_break_left=True)
    other = (i < L) & (i != first) & (i != second)
    outranks = (h[:, None] > h[None, :]) | ((h[:, None] == h[None, :]) & (i[:, None] < i[None, :]))
    rank = tl.sum((other[:, None] & outranks).to(tl.int32), 0)
    tl.store(order, first)
    tl.store(order + 1, second)
    tl.store(order + 2 + rank, i, other)
    mean = tl.sum(tl.exp2(-tl.abs(z[:, None] - z[None, :])) * w[None, :], 1)
    tl.store(kmean + i, mean)
    tl.store(coords + i, z)
    tl.store(hazard + i, h)
    tl.store(prior + i, w)


@triton.jit
def _integrals(table, order, prior, coords, hazard, kmean, coeff, utility, quality, L: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, 16)
    j = tl.arange(0, 4)
    slot = tl.load(table + 4 * row + j)
    cuts = tl.load(order + slot)
    x = tl.load(coords + i)
    w = tl.load(prior + i)
    c = cuts[:, None]
    pos = i[None, :]
    below = c <= pos
    left = tl.max(tl.where(below, c, -1), 0)
    right = tl.min(tl.where(~below, c, L), 0)
    left_ok = left >= 0
    right_ok = right < L
    u = tl.exp2(-tl.abs(x - tl.load(coords + tl.maximum(0, left))))
    v = tl.exp2(-tl.abs(x - tl.load(coords + tl.minimum(L - 1, right))))
    den = 1.0 - u * u * v * v
    # The covariance bridge on a one-dimensional Markov chain has only two nonzero coefficients.
    a = tl.where(den > 1.0e-12, u * (1.0 - v * v) / tl.maximum(den, 1.0e-30), 1.0)
    b = tl.where(den > 1.0e-12, v * (1.0 - u * u) / tl.maximum(den, 1.0e-30), 0.0)
    a = tl.where(left_ok, tl.where(right_ok, a, u), 0.0)
    b = tl.where(right_ok, tl.where(left_ok, b, v), 0.0)
    z = tl.sum(
        w[None, :]
        * (
            tl.where(c == left[None, :], a[None, :], 0.0)
            + tl.where(c == right[None, :], b[None, :], 0.0)
        ),
        1,
    )
    tl.store(coeff + row * 4 + j, z)
    tl.store(utility + row, tl.sum(z * tl.load(kmean + cuts), 0))
    tl.store(quality + row, tl.sum(tl.load(hazard + cuts), 0))


@triton.jit
def _finish(
    table, order, coeff, utility, quality, hazard, out, prior, N: tl.constexpr, W: tl.constexpr
):
    a = tl.arange(0, W)
    val = tl.load(utility + a, a < N, -2.0)
    best = tl.max(val, 0)
    tie = tl.load(quality + a, a < N, 0.0)
    row = tl.argmax(tl.where((a < N) & (val >= best - 1.0e-12), tie, -1.0), 0, tie_break_left=True)
    j = tl.arange(0, 4)
    ids = tl.load(order + tl.load(table + row * 4 + j))
    mass = tl.load(coeff + row * 4 + j)
    h = tl.load(hazard + ids)
    tl.store(prior, 0.2 + 0.8 * tl.maximum(0.0, 1.0 - tl.sum(mass, 0)))
    for a0 in tl.static_range(4):
        peak = tl.max(h, 0)
        id = tl.min(tl.where(h == peak, ids, 16), 0)
        tl.store(out + a0, id)
        tl.store(prior + 1 + a0, 0.8 * tl.sum(tl.where(ids == id, mass, 0.0), 0))
        h = tl.where(ids == id, -1.0, h)


class CovarianceCuts:
    def __init__(self, device, limit):
        self.limit = limit
        slots = [(0, 1, i, j) for i, j in combinations(range(2, limit), 2)]
        self.table = torch.tensor(slots, dtype=torch.int32, device=device)
        self.order = torch.empty(16, dtype=torch.int32, device=device)
        self.prior = torch.empty(5, dtype=torch.float32, device=device)
        self.w, self.z, self.h, self.mean = [
            torch.empty(16, dtype=torch.float64, device=device) for _ in range(4)
        ]
        self.coeff = torch.empty((len(slots), 4), dtype=torch.float64, device=device)
        self.utility, self.quality = [
            torch.empty(len(slots), dtype=torch.float64, device=device) for _ in range(2)
        ]

    def choose(self, p, out):
        n = len(self.table)
        _units[(1,)](p, self.w, self.z, self.h, self.mean, self.order, self.limit)
        _integrals[(n,)](
            self.table,
            self.order,
            self.w,
            self.z,
            self.h,
            self.mean,
            self.coeff,
            self.utility,
            self.quality,
            self.limit,
        )
        _finish[(1,)](
            self.table,
            self.order,
            self.coeff,
            self.utility,
            self.quality,
            self.h,
            out,
            self.prior,
            n,
            triton.next_power_of_2(n),
        )
