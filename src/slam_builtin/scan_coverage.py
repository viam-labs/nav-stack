"""The directions a lidar's returns come from: the arc it really sees.

A lidar's status entry gives its mount and its ranges, but not which way it
looks. A dome lidar that faces ahead (the RoboSense Airy on an AgiBot D2 Max
sees the half of the room in front of it and nothing behind) and a lidar
that turns all the way round read the same there, so a viewer drew both as a
full turn. ``ScanCoverage`` counts, for one lidar, the bearings its kept
returns have come from, about its mount, and reports the arc they cover.

The arc is measured, not configured, so it also holds for a lidar whose
field of view nobody wrote down. Its limit: a direction counts only once
returns have come from it, so an all-round lidar that has only ever faced
open space beyond its range on one side reads narrower until something
there comes into range.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

# Width of one bearing bin, and how many make the full turn.
BIN_DEG = 5.0
_BINS = int(round(360.0 / BIN_DEG))
# Returns one scan needs in a bin to count there, and scans that must count
# before the bin is seen: a stray return or two never widens the arc.
MIN_POINTS = 2
MIN_SCANS = 3
# Scans taken before an arc is reported at all.
READY_SCANS = 30
# Returns nearer the mount than this (m, level distance) are left out: a
# point almost straight above or below the lidar has no steady bearing.
NEAR_M = 0.3
# An unseen gap narrower than this is a pillar or the robot's own body in
# the way, not the edge of the field of view: the lidar sees all round.
FULL_GAP_DEG = 45.0


class ScanCoverage:
    """Bearings one lidar's returns have come from, about its mount."""

    def __init__(self) -> None:
        self._hits = np.zeros(_BINS, dtype=np.int32)
        self._scans = 0
        self._mount: Optional[Tuple[float, ...]] = None
        self._last_key: Optional[int] = None

    @property
    def scans(self) -> int:
        return self._scans

    def add(self, points_xy: np.ndarray, mount: Sequence[float]) -> None:
        """Count one scan's returns: base-frame XY points, and the lidar's mount.

        ``mount`` begins with the mount's x and y; the rest of the mount (its
        height and turn) may follow. The same scan handed in twice running
        counts once (a shared-memory frame is read again each turn until the
        driver writes the next). A mount that changes at all, as when the
        frame system's mount replaces the config's, starts the count over.
        """
        mount = tuple(float(v) for v in mount)
        if mount != self._mount:
            self._hits[:] = 0
            self._scans = 0
            self._mount = mount
            self._last_key = None
        pts = np.asarray(points_xy, dtype=float)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
            return
        key = hash((pts.shape[0], pts[:, :2].astype(np.float32).tobytes()))
        if key == self._last_key:
            return
        self._last_key = key
        dx = pts[:, 0] - mount[0]
        dy = pts[:, 1] - mount[1]
        ok = np.isfinite(dx) & np.isfinite(dy) & (np.hypot(dx, dy) >= NEAR_M)
        if not ok.any():
            return
        bearing = np.degrees(np.arctan2(dy[ok], dx[ok]))
        bins = np.floor((bearing + 180.0) / BIN_DEG).astype(np.int64) % _BINS
        counted = np.bincount(bins, minlength=_BINS) >= MIN_POINTS
        # Capped where a bin counts as seen, so the count never overflows.
        self._hits = np.minimum(self._hits + counted, MIN_SCANS).astype(np.int32)
        self._scans += 1

    def arc(self) -> Optional[dict]:
        """The arc seen so far, or None while too few scans have come.

        ``center_deg`` and ``width_deg`` are in the base frame, about the
        mount: 0 is straight ahead and positive is to the left.
        ``width_deg`` 360 means all round.
        """
        if self._scans < READY_SCANS:
            return None
        seen = self._hits >= MIN_SCANS
        if not seen.any():
            return None
        start, length = _largest_gap(seen)
        gap_deg = length * BIN_DEG
        if gap_deg < FULL_GAP_DEG:
            return {"center_deg": 0.0, "width_deg": 360.0, "scans": self._scans}
        gap_center = -180.0 + (start + length / 2.0) * BIN_DEG
        center = math.remainder(gap_center + 180.0, 360.0)
        return {
            # ``+ 0.0`` turns a rounded -0.0 into 0.0.
            "center_deg": round(center, 1) + 0.0,
            "width_deg": round(360.0 - gap_deg, 1),
            "scans": self._scans,
        }


def _largest_gap(seen: np.ndarray) -> Tuple[int, int]:
    """``(first bin, bins)`` of the longest run of unseen bins, round the circle.

    ``seen`` must hold at least one seen bin.
    """
    n = len(seen)
    first = int(np.argmax(seen))
    best_start, best_len, run = 0, 0, 0
    for i in range(1, n + 1):
        if seen[(first + i) % n]:
            run = 0
            continue
        run += 1
        if run > best_len:
            best_len = run
            best_start = (first + i - run + 1) % n
    return best_start, best_len
