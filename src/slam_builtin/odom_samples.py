"""Odometry readings kept with the time each was taken."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

from ..geom import conversions as conv


def sample_at(hist: list, t: float) -> tuple[float, Optional[conv.OdomReading]]:
    """The reading at monotonic ``t``, between the two around it in ``hist``."""
    after = next((k for k, (when, _r) in enumerate(hist) if when >= t), None)
    if after is None:
        return hist[-1]
    if after == 0:
        return hist[0]
    (t0, r0), (t1, r1) = hist[after - 1], hist[after]
    if r0.pose is None or r1.pose is None or t1 <= t0:
        return t1, r1
    a = (t - t0) / (t1 - t0)
    step = conv.compose_poses(conv.invert_pose(r0.pose), r1.pose)
    pose = conv.compose_poses(
        r0.pose, conv.Pose2D(a * step.x, a * step.y, a * step.theta)
    )
    return t, replace(r1, pose=pose)
