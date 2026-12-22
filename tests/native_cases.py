"""Generated inputs for the tests of SLAM's C routines (src/native).

Each C routine replaced NumPy code. Before the NumPy code was removed, it was
run on these inputs and the sha256 of its outputs recorded in the tests; the
fingerprints were the same on macOS arm64, Linux arm64 and Linux amd64. The
generator is self-contained so the inputs never change with the NumPy version.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable

import numpy as np

CLEARED = np.float32(-2.125)  # occupancy.CLEARED_LOG_ODDS
_MASK = (1 << 64) - 1


class Rand:
    """xorshift64*: the same numbers on every machine and Python version."""

    def __init__(self, seed: int):
        self.s = ((seed + 1) * 0x9E3779B97F4A7C15) & _MASK or 1

    def next(self) -> int:
        s = self.s
        s ^= s >> 12
        s ^= (s << 25) & _MASK
        s ^= s >> 27
        self.s = s
        return (s * 0x2545F4914F6CDD1D) & _MASK

    def between(self, lo: int, hi: int) -> int:
        return lo + (self.next() >> 11) % (hi - lo + 1)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * ((self.next() >> 11) / float(1 << 53))

    def per_mille(self) -> int:
        return (self.next() >> 11) % 1000


def fingerprint(arrays: Iterable[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


# -- ray painting (occupancy._paint_rays) -------------------------------------


def _log_odds(r: Rand, h: int, w: int, extremes: bool) -> np.ndarray:
    out = np.empty((h, w), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            p = r.per_mille()
            if p < 400:
                v = 0.0
            elif p < 450:
                v = CLEARED
            elif extremes and p < 470:
                v = 0.05
            elif extremes and p < 490:
                v = -0.05
            elif extremes and p < 500:
                v = 4.5
            else:
                v = r.between(-90, 90) * 0.05
            out[i, j] = v
    return out


def paint_case(seed: int):
    """``(lo, row0, col0, rows1, cols1, protect, offset)``."""
    r = Rand(seed)
    h, w = r.between(1, 60), r.between(1, 60)
    lo = _log_odds(r, h, w, extremes=True)
    row0, col0 = r.between(-5, h + 4), r.between(-5, w + 4)
    n = r.between(0, 120)
    reach = r.between(1, 90)
    rows1 = np.array([row0 + r.between(-reach, reach) for _ in range(n)], np.int32)
    cols1 = np.array([col0 + r.between(-reach, reach) for _ in range(n)], np.int32)
    rows1[: n // 10] = row0  # rays of no length
    cols1[: n // 10] = col0
    protect = _log_odds(r, r.between(1, 70), r.between(1, 70), extremes=False)
    offset = (r.between(-20, 20), r.between(-20, 20))
    return lo, row0, col0, rows1, cols1, protect, offset


# -- loop closure's lattice sum (loop_closure._lattice_sum) -------------------


def lattice_case(seed: int):
    """``((h, w, res, origin_x, origin_y, table), pts, x0, y0, yaw, offs)``."""
    r = Rand(seed)
    h, w = r.between(1, 70), r.between(1, 70)
    res = [0.05, 0.1, 0.025][r.between(0, 2)]
    ox, oy = r.uniform(-3, 3), r.uniform(-3, 3)
    table = np.array(
        [[r.between(-7, 10) for _ in range(w + 2)] for _ in range(h + 2)],
        dtype=np.int16,
    ).ravel()
    n = r.between(0, 150)
    span_x, span_y = w * res, h * res
    pts = np.array(
        [
            [
                r.uniform(-0.6 * span_x, 0.6 * span_x),
                r.uniform(-0.6 * span_y, 0.6 * span_y),
            ]
            for _ in range(n)
        ],
        dtype=np.float64,
    ).reshape(n, 2)
    x0 = ox + r.uniform(0.0, span_x)
    y0 = oy + r.uniform(0.0, span_y)
    yaw = r.uniform(-math.pi, math.pi)
    k = r.between(0, 12)
    step = r.between(1, 4)
    offs = np.arange(-k, k + 1, dtype=np.int64) * step
    return (h, w, res, ox, oy, table), pts, x0, y0, yaw, offs


# -- scan-match scoring (scan_match._candidate_scores_with_coverage) ----------


def scoring_case(seed: int):
    """``((grid, res, origin_x, origin_y), lookup, scan_xy, cand_x, cand_y, yaw)``."""
    r = Rand(seed)
    h, w = r.between(1, 70), r.between(1, 70)
    res = [0.05, 0.1][r.between(0, 1)]
    ox, oy = r.uniform(-3, 3), r.uniform(-3, 3)
    grid = np.empty((h, w), dtype=np.int16)
    lookup = np.empty((h, w), dtype=bool)
    for i in range(h):
        for j in range(w):
            p = r.per_mille()
            if p < 250:
                grid[i, j] = -1
            elif p < 600:
                grid[i, j] = 0
            elif p < 800:
                grid[i, j] = 100
            else:
                grid[i, j] = r.between(1, 99)
            lookup[i, j] = grid[i, j] >= 50 or r.per_mille() < 80
    n = r.between(0, 200)
    span_x, span_y = w * res, h * res
    scan_xy = np.array(
        [
            [
                r.uniform(-0.7 * span_x, 0.7 * span_x),
                r.uniform(-0.7 * span_y, 0.7 * span_y),
            ]
            for _ in range(n)
        ],
        dtype=np.float64,
    ).reshape(n, 2)
    k = r.between(1, 60)
    cand_x = np.array([ox + r.uniform(-0.2 * span_x, 1.2 * span_x) for _ in range(k)])
    cand_y = np.array([oy + r.uniform(-0.2 * span_y, 1.2 * span_y) for _ in range(k)])
    yaw = r.uniform(-math.pi, math.pi)
    return (grid, res, ox, oy), lookup, scan_xy, cand_x, cand_y, yaw


# -- map health's doubled walls (map_health._ghost_mask) -----------------------


def ghost_case(seed: int):
    """``(occ, free, res)``."""
    r = Rand(seed)
    h, w = r.between(1, 90), r.between(1, 90)
    occ = np.zeros((h, w), dtype=bool)
    free = np.zeros((h, w), dtype=bool)
    wall_p = r.between(20, 250)
    free_p = r.between(300, 950)
    for i in range(h):
        for j in range(w):
            if r.per_mille() < wall_p:
                occ[i, j] = True
            elif r.per_mille() < free_p:
                free[i, j] = True
    res = [0.05, 0.1, 0.025, 0.2][r.between(0, 3)]
    return occ, free, res
