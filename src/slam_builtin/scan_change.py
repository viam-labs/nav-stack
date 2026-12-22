"""Has the view from a robot standing still changed since it was painted?"""

from __future__ import annotations

import numpy as np

# A change counts when a run of neighboring beams, at least this wide where
# it is nearest, now ends this much nearer or farther, or now hits where it
# did not (or the other way round): a door, a person, a chair. One stray
# return is a single beam and does not count.
MIN_JUMP_M = 0.2
MIN_WIDTH_M = 0.2
MIN_BEAMS = 3
# Farther than this a change waits for the next parked repaint: weak far
# returns come and go from scan to scan.
MAX_RANGE_M = 8.0


def view_changed(
    before: np.ndarray,
    after: np.ndarray,
    angle_increment: float,
    *,
    shift_bins: int = 0,
) -> bool:
    """True when ``after`` differs from ``before`` by something solid nearby.

    Both are ranges over the same beams. ``shift_bins`` is how far the robot
    turned between them, in beams: beam ``i`` of ``after`` looks where beam
    ``i + shift_bins`` of ``before`` did. A NaN beam was blanked (a person
    masked out) and says nothing either way; an infinite one saw nothing.
    """
    old = np.asarray(before, dtype=float)
    new = np.asarray(after, dtype=float)
    inc = float(angle_increment)
    if old.shape != new.shape or old.ndim != 1 or old.size == 0 or not inc > 0.0:
        return False
    if shift_bins:
        old = np.roll(old, -int(shift_bins))
    old_hit = np.isfinite(old)
    new_hit = np.isfinite(new)
    both = old_hit & new_hit
    near = np.full(old.shape, np.inf)
    near[old_hit] = old[old_hit]
    near[new_hit] = np.minimum(near[new_hit], new[new_hit])
    jumped = np.zeros(old.shape, dtype=bool)
    jumped[both] = np.abs(new[both] - old[both]) > MIN_JUMP_M
    known = ~np.isnan(old) & ~np.isnan(new)
    changed = known & (jumped | (old_hit ^ new_hit)) & (near <= MAX_RANGE_M)
    if not changed.any():
        return False
    if changed.all():
        return True
    # Runs of changed beams, the scan being a circle: start at an unchanged one.
    start = int(np.argmin(changed))
    ring = np.roll(changed, -start)
    width = np.roll(near, -start) * inc
    edges = np.flatnonzero(np.diff(np.concatenate(([0], ring.astype(np.int8), [0]))))
    for lo, hi in zip(edges[::2], edges[1::2]):
        if hi - lo >= MIN_BEAMS and float(width[lo:hi].sum()) >= MIN_WIDTH_M:
            return True
    return False
