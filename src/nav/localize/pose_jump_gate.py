"""Confirm large automatic pose jumps before applying them.

Tick-level builtin scan matching already requires agreeing frames for big
corrections. Async paths (periodic relocalize, mapping revisit, seed /
startup localize) historically applied a single match — including weak
full-map peaks that yank the robot metres away. This gate is the shared
policy for those paths; idle manual ``relocalize`` / ``apply=true`` bypasses
it. Mid-nav force-apply is capped separately (see Slam
``localize_mid_nav_apply_max_*``) so a refine cannot teleport past ~1 m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ...geom import conversions as conv


@dataclass(frozen=True)
class JumpDecision:
    should_apply: bool
    large_jump: bool
    confirm_count: int
    confirm_needed: int
    # apply_small | apply_confirmed | awaiting_confirm | awaiting_view | forced
    status: str
    shift_m: float
    shift_deg: float


class PoseJumpGate:
    """Require N agreeing candidates before applying a large map jump.

    With ``views`` (a movement sensor whose pose SLAM trusts, such as a
    lidar-inertial odometry), the confirmations must also come from places
    the robot has moved or turned between, and they agree when they ask for
    the same correction of the odometry rather than the same map pose. A
    narrow lidar's single scan can fit two places equally well (the X2's
    100-degree view at 0.75-1.25 m fit a place 3.6 m away and 124 degrees
    round better than where it stood), and a robot standing still sees the
    same view at every check, so two checks agreeing from one spot proved
    nothing. A look-alike stops fitting once the robot has walked or turned;
    the right correction keeps fitting. While a jump waits for another view
    its status is ``awaiting_view``, not ``awaiting_confirm``: the published
    pose still holds, so navigation is not stopped, which would keep the
    robot from ever reaching another view.
    """

    def __init__(
        self,
        *,
        confirm_count: int = 2,
        agree_m: float = 0.4,
        agree_deg: float = 15.0,
        large_m: float = 0.75,
        large_deg: float = 25.0,
        views: bool = False,
        view_m: float = 0.5,
        view_deg: float = 20.0,
    ):
        self.confirm_needed = max(1, int(confirm_count))
        self.agree_m = max(0.0, float(agree_m))
        self.agree_deg = max(0.0, float(agree_deg))
        self.large_m = max(0.0, float(large_m))
        self.large_deg = max(0.0, float(large_deg))
        self.views = bool(views)
        self.view_m = max(0.0, float(view_m))
        self.view_deg = max(0.0, float(view_deg))
        self._pending: Optional[conv.Pose2D] = None
        # With views: the robot's published pose at the latest confirmation
        # (with ``_pending``, the correction asked for) and at each one.
        self._pending_from: Optional[conv.Pose2D] = None
        self._seen_from: list = []
        self._count = 0

    # With views, a jump this large already needs confirming. The X2's
    # periodic relocalize took a single 0.5 m / 10 degree look-alike as
    # small and applied it at once.
    VIEWS_LARGE_M = 0.5
    VIEWS_LARGE_DEG = 10.0

    @classmethod
    def for_config(cls, cfg) -> "PoseJumpGate":
        """The SLAM service's gate: with views when SLAM trusts the movement
        sensor's pose (``movement_sensor_pose``)."""
        views = bool(getattr(cfg, "movement_sensor_pose", False))
        large_m = float(cfg.localize_jump_large_m)
        large_deg = float(cfg.localize_jump_large_deg)
        if views:
            large_m = min(large_m, cls.VIEWS_LARGE_M)
            large_deg = min(large_deg, cls.VIEWS_LARGE_DEG)
        return cls(
            confirm_count=cfg.localize_jump_confirm_count,
            agree_m=cfg.localize_jump_agree_m,
            agree_deg=cfg.localize_jump_agree_deg,
            large_m=large_m,
            large_deg=large_deg,
            views=views,
            view_m=float(getattr(cfg, "localize_jump_view_m", 0.5)),
            view_deg=float(getattr(cfg, "localize_jump_view_deg", 20.0)),
        )

    def clear(self) -> None:
        self._pending = None
        self._pending_from = None
        self._seen_from = []
        self._count = 0

    def snapshot(self) -> dict:
        pending = None
        if self._pending is not None:
            pending = {
                "x": self._pending.x,
                "y": self._pending.y,
                "theta": self._pending.theta,
            }
        out = {
            "confirm_count": self._count,
            "confirm_needed": self.confirm_needed,
            "pending": pending,
        }
        if self.views:
            out["confirm_views"] = len(self._seen_from)
        return out

    def evaluate(
        self,
        current: conv.Pose2D,
        candidate: conv.Pose2D,
        *,
        force: bool = False,
        views: Optional[bool] = None,
    ) -> JumpDecision:
        """``views`` overrides the gate's own setting for this check (startup
        localization, where the robot's pose is a guess, passes False)."""
        shift_m = math.hypot(candidate.x - current.x, candidate.y - current.y)
        shift_deg = abs(
            math.degrees(conv.normalize_angle(candidate.theta - current.theta))
        )
        large = shift_m >= self.large_m or shift_deg >= self.large_deg
        use_views = self.views if views is None else bool(views)
        if use_views and large and not force and self.confirm_needed > 1:
            return self._evaluate_views(current, candidate, shift_m, shift_deg)

        if force:
            self.clear()
            return JumpDecision(
                should_apply=True,
                large_jump=large,
                confirm_count=self.confirm_needed,
                confirm_needed=self.confirm_needed,
                status="forced",
                shift_m=shift_m,
                shift_deg=shift_deg,
            )

        if not large:
            self.clear()
            return JumpDecision(
                should_apply=True,
                large_jump=False,
                confirm_count=0,
                confirm_needed=self.confirm_needed,
                status="apply_small",
                shift_m=shift_m,
                shift_deg=shift_deg,
            )

        if self.confirm_needed <= 1:
            self.clear()
            return JumpDecision(
                should_apply=True,
                large_jump=True,
                confirm_count=1,
                confirm_needed=1,
                status="apply_confirmed",
                shift_m=shift_m,
                shift_deg=shift_deg,
            )

        if self._pending is not None and self._poses_agree(candidate, self._pending):
            self._count += 1
            self._pending = candidate
        else:
            self._pending = candidate
            self._count = 1

        if self._count >= self.confirm_needed:
            self.clear()
            return JumpDecision(
                should_apply=True,
                large_jump=True,
                confirm_count=self.confirm_needed,
                confirm_needed=self.confirm_needed,
                status="apply_confirmed",
                shift_m=shift_m,
                shift_deg=shift_deg,
            )

        return JumpDecision(
            should_apply=False,
            large_jump=True,
            confirm_count=self._count,
            confirm_needed=self.confirm_needed,
            status="awaiting_confirm",
            shift_m=shift_m,
            shift_deg=shift_deg,
        )

    def _evaluate_views(
        self,
        current: conv.Pose2D,
        candidate: conv.Pose2D,
        shift_m: float,
        shift_deg: float,
    ) -> JumpDecision:
        agrees = False
        if self._pending is not None and self._pending_from is not None:
            # The correction asked for before, carried to where the robot is now.
            correction = conv.compose_poses(
                self._pending, conv.invert_pose(self._pending_from)
            )
            agrees = self._poses_agree(
                candidate, conv.compose_poses(correction, current)
            )
        if agrees:
            if all(not self._same_view(current, seen) for seen in self._seen_from):
                self._seen_from.append(current)
                self._count += 1
        else:
            self._seen_from = [current]
            self._count = 1
        self._pending = candidate
        self._pending_from = current
        if self._count >= self.confirm_needed:
            self.clear()
            return JumpDecision(
                should_apply=True,
                large_jump=True,
                confirm_count=self.confirm_needed,
                confirm_needed=self.confirm_needed,
                status="apply_confirmed",
                shift_m=shift_m,
                shift_deg=shift_deg,
            )
        return JumpDecision(
            should_apply=False,
            large_jump=True,
            confirm_count=self._count,
            confirm_needed=self.confirm_needed,
            status="awaiting_view",
            shift_m=shift_m,
            shift_deg=shift_deg,
        )

    def _same_view(self, a: conv.Pose2D, b: conv.Pose2D) -> bool:
        if math.hypot(a.x - b.x, a.y - b.y) >= self.view_m:
            return False
        dyaw = abs(math.degrees(conv.normalize_angle(a.theta - b.theta)))
        return dyaw < self.view_deg

    def _poses_agree(self, a: conv.Pose2D, b: conv.Pose2D) -> bool:
        if math.hypot(a.x - b.x, a.y - b.y) > self.agree_m:
            return False
        dyaw = abs(math.degrees(conv.normalize_angle(a.theta - b.theta)))
        return dyaw <= self.agree_deg


def should_hold_drive_for_pose_jump(check: Optional[object]) -> bool:
    """True when nav must stop for a localization jump / uncertainty hold.

    Holds for:
    - ``awaiting_confirm`` — large jump gated until N agreeing matches
    - ``nav_hold`` — during nav, large false peak and/or soft loc where the
      published pose no longer explains the scan (do not keep driving)

    Does **not** hold for ``soft_loc_resume`` (soft quality, no large jump,
    hold timer expired — continue on the published pose) or ``refused_large``
    (mid-nav refine rejected a hallway-sized yank — keep the published pose).
    """
    if not isinstance(check, dict):
        return False
    return str(check.get("status") or "") in ("awaiting_confirm", "nav_hold")


def stuck_refine_decision(
    *,
    shift_m: float,
    shift_deg: float,
    score: float,
    prior_score: Optional[float],
    ambiguous: bool,
    prior_ray_mae_m: Optional[float] = None,
    ray_mae_m: Optional[float] = None,
    max_shift_m: float = 1.0,
    max_shift_deg: float = 30.0,
) -> str:
    """Whether a stuck-nav local match may move the published pose.

    Returns ``apply`` or a refusal reason. A hallway-scale or ambiguous peak
    stays put. A match that barely moves, or does not explain the scan better
    than the published pose, stays put too.
    """
    if ambiguous:
        return "ambiguous"
    if (
        not math.isfinite(shift_m)
        or not math.isfinite(shift_deg)
        or not math.isfinite(score)
    ):
        return "bad_match"
    if shift_m > float(max_shift_m) or shift_deg > float(max_shift_deg):
        return "shift_too_large"
    if shift_m < 0.08 and shift_deg < 6.0:
        return "pose_fits"
    if score < 0.22:
        return "low_score"
    prior_ok = prior_score is not None and math.isfinite(float(prior_score))
    if prior_ok:
        if not candidate_beats_previous(
            previous_score=float(prior_score),
            candidate_score=score,
            shift_m=shift_m,
            shift_deg=shift_deg,
            previous_ray_mae_m=prior_ray_mae_m,
            candidate_ray_mae_m=ray_mae_m,
        ):
            return "does_not_beat_prior"
        return "apply"
    if score < 0.35:
        return "low_score"
    return "apply"


def candidate_beats_previous(
    *,
    previous_score: float,
    candidate_score: float,
    shift_m: float,
    shift_deg: float,
    previous_ray_mae_m: Optional[float] = None,
    candidate_ray_mae_m: Optional[float] = None,
) -> bool:
    """True if the jumped pose is a clear win over staying put.

    Large jumps need a stronger score margin (same idea as tick ``refine_pose``)
    so a weak secondary peak cannot yank the robot metres away while the scan
    still fits the previous pose.
    """
    if not math.isfinite(candidate_score):
        return False
    if not math.isfinite(previous_score):
        return True
    dyaw_rad = math.radians(abs(float(shift_deg)))
    # Mild bar: base + distance + yaw. A 7 m false peak must beat previous by ~0.8.
    need = 0.06 + 0.10 * max(0.0, float(shift_m)) + 0.08 * (dyaw_rad / (math.pi / 4.0))
    if candidate_score < previous_score + need:
        return False
    # Prefer previous when its ray alignment is clearly better.
    if (
        previous_ray_mae_m is not None
        and candidate_ray_mae_m is not None
        and math.isfinite(previous_ray_mae_m)
        and math.isfinite(candidate_ray_mae_m)
        and previous_ray_mae_m + 0.15 < candidate_ray_mae_m
    ):
        return False
    return True
