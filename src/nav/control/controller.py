"""Path-following controller built on simple_motion P-control + obstacle cone."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

import numpy as np

from ...config import DIFFERENTIAL, OMNI, SIDEWAYS_KINEMATICS
from ...geom import conversions as conv
from ..motion.base_envelope import (
    CRAWL_FLOOR_MPS,
    LIN_EPS_MPS,
    SPIN_VX_FLOOR_MPS,
    fit_kinematics,
)
from ..motion.simple_motion import (
    DriveCommand,
    ObstacleConfig,
    SimpleMotionConfig,
    apply_obstacle_avoidance,
    apply_velocity_floor,
    cone_min_range,
    distance_m,
    forward_clearance_m,
    heading_error_rad,
    spin_clearance_m,
)
from ..planning.local_costmap import (
    LocalCostmapView,
    spin_disc_blocked,
)
from ..planning.local_planner import LocalPlannerConfig, compute_local_command
from ..planning.path_utils import closest_point_on_path, signed_crosstrack_m
from ..thresholds import SPIN_CLEAR_MARGIN_M, TRANSLATE_YAW_CAP_RAD_S
from ..types import Path2D, Pose2D

# Re-exports for tests / older call sites that imported these names here.
from .escape import rear_open as _rear_open_for_unstick  # noqa: F401
from .escape import reverse_command as _narrow_reverse_command  # noqa: F401
from .escape import try_reverse as _try_narrow_reverse
from .footprint_guard import FootprintGuard, obstacle_points


@dataclass
class FollowerConfig:
    """Regulated Pure Pursuit for diff-drive / skid-steer.

    Lookahead is velocity-scaled: ``L = clamp(v · lookahead_time_s, min, max)``;
    ``lookahead_m`` is used when the commanded speed is unknown or ~0. Steering
    is geometric (``κ = 2·y_l / L²``, ``ω = v·κ``) so slowing down never
    tightens the turn, and the lookahead low-passes SLAM pose jitter.
    """

    # Longer lookahead damps soft-loc / heading jitter on skid-steer. Mid-path
    # S-curves still hunt around L≈1.0 m; 1.1–1.8 m trades a bit more corner
    # cut (still inside clearance_preference) for a straighter trail.
    lookahead_m: float = 1.35
    min_lookahead_m: float = 1.1
    max_lookahead_m: float = 1.8
    lookahead_time_s: float = 3.0
    # EMA weight on *new* curvature (rest from previous tick). Lower = calmer
    # mid-path ω; 0.25 ≈ 0.4 s memory at 10 Hz.
    curvature_smoothing: float = 0.25
    # Ignore |y_l| below this when computing κ so pose noise and densify jogs
    # do not flip vθ every tick on a long straight. Rotate-to-heading still
    # uses the raw bearing.
    crosstrack_deadband_m: float = 0.06
    approach_dist_m: float = 0.35
    waypoint_tolerance_m: float = 0.15
    # Rotate-to-heading: stop translating when the lookahead bearing exceeds
    # ``rotate_in_place_rad``; keep rotating until it drops under
    # ``rotate_exit_rad`` (hysteresis so we do not toggle spin/translate).
    # 60° (not the usual 45°): with curvature-regulated speed a 90° corner is a
    # slow tight arc, and a 45° trigger turned every corner into stop-spin-go.
    rotate_in_place_rad: float = math.radians(60.0)
    rotate_exit_rad: float = math.radians(25.0)
    # Turn to the goal heading anywhere inside the XY tolerance, without
    # creeping closer to the point first.
    goal_spin_in_tolerance: bool = False
    rotate_vel_rad_s: float = 0.6
    # Curvature regulation: below this turn radius, scale v by r / r_min so the
    # robot slows into corners instead of carving them at cruise.
    regulated_min_radius_m: float = 0.7
    regulated_min_speed_mps: float = 0.15
    # Skid-steer wheel constraint. Inner wheel speed is ``vx - |vθ|·half_track``;
    # Viam wheeled bases reject commands whose inner wheel is "nearly 0" RPM and
    # the retry path turns the arc into a pure spin — which is how a regulated
    # corner arc became stop-spin-go on the robot. Arcs are kept such that
    # ``vx - |vθ|·half_track >= wheel_min_speed`` and radius ≥ min_turn_radius.
    # Supervisor sets half_track from robot_radius (≈0.6·r).
    wheel_half_track_m: float = 0.27
    wheel_min_speed_mps: float = 0.06
    min_turn_radius_m: Optional[float] = None
    # Car-like base: arcs up to ``ackermann_arc_max_rad`` off the nose instead
    # of stopping to turn; past that, turn intent for the guard's maneuver.
    ackermann: bool = False
    ackermann_arc_max_rad: float = math.radians(100.0)
    # Command slew limits. The base has no onboard ramp, so every handoff
    # between command sources (pursuit / DWA / reactive avoid / planning stop)
    # used to step vx and vθ in a single tick — that is the visible jerk.
    # Braking to a standstill is exempt (see ``limit_twist_rate``).
    max_linear_accel_mps2: float = 0.8
    max_linear_decel_mps2: float = 1.2
    max_angular_accel_rad_s2: float = 2.0
    motion: SimpleMotionConfig = field(default_factory=SimpleMotionConfig)
    obstacle: Optional[ObstacleConfig] = None
    # How the base moves (``config.KINEMATICS``). A ``crab`` or ``omni`` base
    # slides at up to ``max_vel_y`` through the last ``slide_max_m`` of a path
    # (``slide_command``).
    kinematics: str = DIFFERENTIAL
    max_vel_y: float = 0.0
    slide_max_m: float = 0.0

    def slides(self) -> bool:
        """Whether the end of a path is driven sideways (``slide_command``)."""
        return (
            self.kinematics in SIDEWAYS_KINEMATICS
            and self.max_vel_y >= LIN_EPS_MPS
            and self.slide_max_m > 0.0
        )

    def effective_min_turn_radius_m(self) -> float:
        if self.min_turn_radius_m is not None:
            return max(0.05, float(self.min_turn_radius_m))
        return float(self.wheel_half_track_m) + 0.15


# Stay above the shared sanitizer floor so an arc is not turned into a spin.
_BASE_CRAWL_FLOOR_MPS = CRAWL_FLOOR_MPS


def _path_length(path: Path2D) -> float:
    pts = path.points
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    return total


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _near_goal_command(
    *,
    yaw_err: float,
    bearing: float,
    dist: float,
    motion: SimpleMotionConfig,
    spin_in_tolerance: bool = False,
) -> DriveCommand:
    """Hold / crawl near the goal without bearing-RIP oscillation.

    Outside ``xy_tolerance`` the normal law tracks bearing-to-point; a 1–2 cm
    overshoot makes that bearing ≈ ±π and commands ±max_vel_theta, then the
    next tick (back inside the ball) flips to final-yaw with the opposite
    sign — classic goal-swing.

    Keep closing XY until a few centimetres from the point, then pure-spin for
    final yaw. Supervisor may still accept XY-only after a yaw align timeout
    once inside the acceptance ball. We do not stop translating at the outer
    ``xy_tolerance`` ball — that left ~0.1–0.25 m residuals while hunting heading.

    Translating cmds must survive ``ViamWorldIO`` base sanitizer: it zeros
    ``|vx| < 0.12`` when ``|vθ| > 0.25`` (and ``|vx| < 0.05`` always). Tiny
    reverse crawls with yaw hunt therefore become pure spin — end wiggle
    with no XY progress.

    Inside ``xy_tolerance``, never pure-spin to face the *point* (that flip-flops
    with final-yaw spin). Soft-crawl or, when already close enough, spin for
    goal θ only.

    ``spin_in_tolerance`` skips the soft crawl: anywhere inside ``xy_tolerance``
    with the heading still off, spin for goal θ. The soft crawl needs a base
    that can hold a few cm/s. One that lurches when it starts passes the point
    on every crawl, so the bearing flips between ahead and behind and it
    shuttles forward and back until the yaw align timeout, never turning.
    """
    xy_tol = motion.xy_tolerance_m
    yaw_tol = motion.yaw_tolerance_rad
    # Nail the point before hunting goal θ (acceptance ball stays xy_tol).
    xy_settle_m = xy_settle_radius_m(xy_tol)
    # Once inside acceptance, prefer final yaw over point-facing RIP so we do
    # not oscillate: face-point → crawl → overshoot → final-yaw → drift → repeat.
    final_yaw_hand_off_m = max(SPIN_VX_FLOOR_MPS, min(xy_tol * 0.5, 0.15))
    yaw_cap = min(0.40, motion.max_angular_rad_s)
    # Keep |vθ| under the sanitizer's SPIN_W_CAP when also translating.
    translate_yaw_cap = min(yaw_cap, TRANSLATE_YAW_CAP_RAD_S)
    # Floor above sanitizer lin_eps and the tiny+turn kill (SPIN_VX_FLOOR).
    crawl_floor = SPIN_VX_FLOOR_MPS
    soft_floor = LIN_EPS_MPS  # pair with small vθ so soft crawl survives

    def _spin_yaw() -> DriveCommand:
        vtheta = _clamp(yaw_err * 0.85, yaw_cap)
        if abs(yaw_err) > yaw_tol and abs(vtheta) < 0.10:
            vtheta = math.copysign(0.10, yaw_err)
        return DriveCommand(0.0, 0.0, vtheta, False)

    def _close_xy(*, soft: bool = False) -> DriveCommand:
        """Close distance to the goal point without pure-spin face-the-point RIP.

        Soft mode never stops to rotate in place: that was the end-of-path
        swing (spin to point bearing, crawl, then spin the other way for θ).
        """
        floor = soft_floor if soft else crawl_floor
        # Soft: scale speed with remaining gap so a 6 cm approach doesn't
        # blast through the settle radius at 0.12 m/s.
        if soft:
            max_crawl = min(0.10, max(floor, dist * 1.2))
        else:
            max_crawl = 0.18
        if abs(bearing) > math.radians(100.0):
            crawl = min(
                max_crawl, max(floor, motion.max_linear_mps * (0.20 if soft else 0.25))
            )
            rev_bearing = conv.normalize_angle(bearing + math.pi)
            # Soft: reverse with almost no yaw so sanitizer keeps vx.
            vth = (
                _clamp(rev_bearing * 0.6, 0.15)
                if soft
                else _clamp(rev_bearing * 1.2, translate_yaw_cap)
            )
            return apply_velocity_floor(
                DriveCommand(
                    -max(floor, min(crawl, dist * 0.8)),
                    0.0,
                    vth,
                    False,
                ),
                motion,
            )
        if abs(bearing) > math.radians(45.0) and not soft:
            # Outside acceptance: face the point first.
            return apply_velocity_floor(
                DriveCommand(0.0, 0.0, _clamp(bearing * 1.5, yaw_cap), False),
                motion,
            )
        crawl = min(
            max_crawl, max(floor, motion.max_linear_mps * (0.20 if soft else 0.30))
        )
        vx = max(floor, min(crawl, dist * (1.2 if soft else 0.8)))
        vth = _clamp(bearing * (1.0 if soft else 1.5), translate_yaw_cap)
        if soft:
            # Keep |vθ| low so soft |vx| survives the sanitizer — even with
            # large bearing (crawl while turning instead of RIP).
            vth = _clamp(bearing * 0.7, 0.15)
            if abs(bearing) > math.radians(60.0):
                # Prefer slow reverse/forward over a long in-place swing.
                vx = max(floor, min(vx, 0.08))
        elif abs(bearing) < math.radians(25.0):
            vth = _clamp(bearing * 0.8, 0.15)
        return apply_velocity_floor(
            DriveCommand(vx, 0.0, vth, False),
            motion,
        )

    # Tight on the point: only final yaw remains.
    if dist <= xy_settle_m:
        return _spin_yaw()

    # Inside acceptance ball: soft-close XY, or hand off to final yaw once
    # close enough that another face-point spin would start the end wiggle.
    if dist <= xy_tol:
        if abs(yaw_err) > yaw_tol and (
            spin_in_tolerance or dist <= final_yaw_hand_off_m
        ):
            return _spin_yaw()
        return _close_xy(soft=True)

    # Still outside XY tolerance: ignore final yaw and close on the point.
    return _close_xy(soft=False)


def xy_settle_radius_m(xy_tolerance_m: float) -> float:
    """Radius at which near-goal stops translating and spins for final yaw.

    Kept small so we park on the point when possible. Below ~3 cm, soft crawl
    (sanitizer lin_eps 0.05 m/s) mostly overshoots, so we spin instead.
    """
    del xy_tolerance_m  # acceptance ball is separate; settle is physical
    return 0.03


def _effective_lookahead(
    cfg: FollowerConfig,
    *,
    speed_mps: float,
    near_goal: bool = False,
) -> float:
    """Velocity-scaled lookahead (RPP): ``clamp(v · t_lookahead, lo, hi)``."""
    lo = min(cfg.min_lookahead_m, cfg.max_lookahead_m)
    hi = max(cfg.min_lookahead_m, cfg.max_lookahead_m)
    if near_goal:
        return lo
    if abs(speed_mps) < LIN_EPS_MPS:
        # Starting / after rotate-to-heading: no speed to scale from.
        return max(lo, min(hi, cfg.lookahead_m))
    return max(lo, min(hi, abs(speed_mps) * cfg.lookahead_time_s))


def update_speed_estimate(prev: float, cmd_vx: float, *, alpha: float = 0.25) -> float:
    """Smoothed forward-speed estimate for the velocity-scaled lookahead.

    Standard RPP scales lookahead from *measured* odometry, which the robot's inertia
    smooths. We only have the last command; feeding it back raw creates a
    limit cycle (slow → shorter L → less curvature → fast → longer L → ...)
    that shows up as alternating vθ every tick through a corner. A ~0.4 s EMA
    stands in for inertia.
    """
    return (1.0 - alpha) * float(prev) + alpha * max(0.0, float(cmd_vx))


def drivable_min_speed(kappa: float, cfg: FollowerConfig) -> float:
    """Slowest ``vx`` at which an arc of curvature ``kappa`` keeps the inner
    wheel above ``wheel_min_speed`` (and clears the base sanitizer floor)."""
    denom = 1.0 - float(cfg.wheel_half_track_m) * abs(kappa)
    if denom <= 1e-3:
        return math.inf
    return max(_BASE_CRAWL_FLOOR_MPS, float(cfg.wheel_min_speed_mps) / denom)


def keep_arc_drivable(
    cmd: DriveCommand, cfg: Optional[FollowerConfig] = None
) -> DriveCommand:
    """Keep a translating arc inside the region the base will actually execute.

    Obstacle slow-down scales ``vx`` toward zero; below the crawl floor the
    sanitizer, and below the inner-wheel minimum the base itself, turn the arc
    into a pure spin (the "crazy arcs" / stop-spin-go at corners). Preserve
    curvature instead: cap it at the minimum turn radius, then raise ``vx`` to
    the slowest speed that still drives that arc and rescale ``vθ`` with it.
    """
    if cmd.done or cmd.vx <= 0.0:
        return cmd
    cfg = cfg if cfg is not None else FollowerConfig()
    kappa = cmd.vtheta / cmd.vx
    kappa_max = 1.0 / cfg.effective_min_turn_radius_m()
    if abs(kappa) > kappa_max:
        kappa = math.copysign(kappa_max, kappa)
    vx = max(cmd.vx, drivable_min_speed(kappa, cfg))
    vx = min(vx, cfg.motion.max_linear_mps) if cfg.motion.max_linear_mps > 0 else vx
    if vx == cmd.vx and kappa == cmd.vtheta / cmd.vx:
        return cmd
    return DriveCommand(vx, cmd.vy, vx * kappa, False)


def limit_twist_rate(
    cmd: DriveCommand,
    prev: Optional[DriveCommand],
    *,
    cfg: FollowerConfig,
    dt_s: float,
) -> DriveCommand:
    """Bound how far a command may move from the one already on the base.

    Applied as the last gate before ``SetVelocity``. Ramping     ``vx`` alone would
    tighten the arc (ω/vx grows), so a translating command keeps its curvature
    by scaling ``vθ`` with the limited speed, then gets re-checked against the
    skid-steer wheel envelope.

    Any command that asks translation to stop takes effect on the same tick —
    the reactive stop bubble, costmap hard stop, wait, and pre-replan stop must
    never be slewed. Only speeding up, changing speed between nonzero values,
    and yaw changes are rate limited. Sideways speed (a ``crab`` or ``omni``
    base) ramps like forward speed, and the result is fitted to what the
    base can drive (``fit_kinematics``).
    """
    if cmd.done:
        return cmd
    dt = max(1e-3, float(dt_s))
    target_vx = float(cmd.vx)
    target_w = float(cmd.vtheta)
    vy = _ramp_sideways(cmd, prev, cfg=cfg, dt_s=dt)
    if abs(target_vx) < 1e-6 and abs(target_w) < 1e-6:
        return fit_kinematics(DriveCommand(0.0, vy, 0.0, False), cfg.kinematics)
    prev_vx = 0.0 if prev is None else float(prev.vx)
    prev_w = 0.0 if prev is None else float(prev.vtheta)

    if abs(target_vx) < 1e-6:
        vx = 0.0
        w = target_w
    else:
        speeding_up = abs(target_vx) > abs(prev_vx) and target_vx * prev_vx >= 0.0
        max_dv = dt * float(
            cfg.max_linear_accel_mps2 if speeding_up else cfg.max_linear_decel_mps2
        )
        vx = prev_vx + max(-max_dv, min(max_dv, target_vx - prev_vx))
        # The first step off zero is often ~accel·period (0.04 m/s), which the
        # base sanitizer drops. A replan stop resets the ramp every attempt,
        # so the cart never leaves the bumper. Jump to a speed the base keeps.
        if 0.0 < abs(vx) < LIN_EPS_MPS <= abs(target_vx):
            vx = math.copysign(LIN_EPS_MPS, target_vx)
        # Preserve the requested arc while the speed ramps.
        w = target_w * (vx / target_vx)
    max_dw = dt * float(cfg.max_angular_accel_rad_s2)
    w = prev_w + max(-max_dw, min(max_dw, w - prev_w))

    out = DriveCommand(vx, vy, w, False)
    if vx > 0.0 and abs(vy) < 1e-9:
        # May raise vx to the slowest speed that still drives this arc; never
        # past what the caller asked for.
        out = keep_arc_drivable(out, cfg)
        out = DriveCommand(min(out.vx, target_vx), out.vy, out.vtheta, False)
    return fit_kinematics(apply_velocity_floor(out, cfg.motion), cfg.kinematics)


def _ramp_sideways(
    cmd: DriveCommand,
    prev: Optional[DriveCommand],
    *,
    cfg: FollowerConfig,
    dt_s: float,
) -> float:
    """Sideways speed after the same slew limits as forward speed.

    A stop takes effect at once, as for ``vx``.
    """
    target = float(cmd.vy)
    if abs(target) < 1e-6 or cfg.kinematics not in SIDEWAYS_KINEMATICS:
        return 0.0
    before = 0.0 if prev is None or prev.done else float(prev.vy)
    speeding_up = abs(target) > abs(before) and target * before >= 0.0
    max_dv = dt_s * float(
        cfg.max_linear_accel_mps2 if speeding_up else cfg.max_linear_decel_mps2
    )
    vy = before + max(-max_dv, min(max_dv, target - before))
    if 0.0 < abs(vy) < LIN_EPS_MPS <= abs(target):
        vy = math.copysign(LIN_EPS_MPS, target)
    return vy


def _prev_curvature(prev_cmd: Optional[DriveCommand]) -> Optional[float]:
    if prev_cmd is None or prev_cmd.done or prev_cmd.vx <= 1e-3:
        return None
    return float(prev_cmd.vtheta) / float(prev_cmd.vx)


# While turning in place toward a point further than this off the nose, the
# turn direction is kept (see ``pursuit_command``).
ROTATE_COMMIT_RAD = math.radians(135.0)


def pursuit_command(
    current: Pose2D,
    target: Pose2D,
    *,
    cfg: FollowerConfig,
    rotate_active: bool = False,
    prev_cmd: Optional[DriveCommand] = None,
    speed_mps: Optional[float] = None,
) -> Tuple[DriveCommand, bool]:
    """Regulated pure pursuit toward the lookahead point ``target``.

    Returns ``(cmd, rotating)`` where ``rotating`` is the rotate-to-heading
    state to feed back next tick (hysteresis). ``prev_cmd`` (last issued
    command) enables curvature smoothing across ticks. ``speed_mps`` is the
    measured forward speed; unknown means cruise.
    """
    motion = cfg.motion
    max_linear = motion.max_linear_mps
    max_angular = motion.max_angular_rad_s

    dx = target.x - current.x
    dy = target.y - current.y
    cth = math.cos(current.theta)
    sth = math.sin(current.theta)
    # Lookahead point in the robot frame.
    x_l = cth * dx + sth * dy
    y_l = -sth * dx + cth * dy
    l2 = x_l * x_l + y_l * y_l
    if l2 < 1e-6:
        return DriveCommand(0.0, 0.0, 0.0, False), False
    alpha = math.atan2(y_l, x_l)

    enter_rad = cfg.ackermann_arc_max_rad if cfg.ackermann else cfg.rotate_in_place_rad
    enter = abs(alpha) > enter_rad
    stay = rotate_active and abs(alpha) > cfg.rotate_exit_rad
    if enter or stay:
        rot_max = min(float(cfg.rotate_vel_rad_s), max_angular)
        rot_floor = min(rot_max, max(motion.min_angular_rad_s, 0.2))
        w = math.copysign(max(min(abs(alpha) * 1.5, rot_max), rot_floor), alpha)
        # Route nearly straight behind: the bearing flips between +160 and
        # -160 degrees when the lookahead point moves a few centimetres, and
        # reversing the turn each time rocked the robot 2 degrees left and
        # right indefinitely. Keep turning the way it is already turning;
        # the long way round costs at most 90 degrees.
        if (
            abs(alpha) > ROTATE_COMMIT_RAD
            and prev_cmd is not None
            and not prev_cmd.done
            and abs(prev_cmd.vx) < 0.02
            and abs(prev_cmd.vtheta) > 0.05
        ):
            w = math.copysign(abs(w), prev_cmd.vtheta)
        return DriveCommand(0.0, 0.0, w, False), True

    y_steer = y_l
    deadband = max(0.0, float(cfg.crosstrack_deadband_m))
    if deadband > 0.0 and abs(y_steer) < deadband:
        y_steer = 0.0
    kappa = 2.0 * y_steer / l2
    # Smooth κ across ticks (pose noise → κ flicker), unless we just started
    # translating (no previous arc to blend with).
    prev_kappa = _prev_curvature(prev_cmd)
    if prev_kappa is not None:
        a = min(1.0, max(0.05, float(cfg.curvature_smoothing)))
        kappa = a * kappa + (1.0 - a) * prev_kappa
    # Skid-steer cannot drive arcs tighter than min_turn_radius while
    # translating (inner wheel → 0 → base rejects → spin). Widen the arc.
    kappa_max = 1.0 / cfg.effective_min_turn_radius_m()
    # Past either radius ω stops growing with κ: the drivable clamp, or the
    # speed regulation that holds ω at v_cruise / regulated_min_radius.
    kappa_lock = kappa_max
    if float(cfg.regulated_min_radius_m) > 1e-6:
        kappa_lock = min(kappa_lock, 1.0 / float(cfg.regulated_min_radius_m))
    saturated = abs(kappa) > kappa_lock
    if abs(kappa) > kappa_max:
        kappa = math.copysign(kappa_max, kappa)
    # Curvature regulation slows v by r/r_min and therefore locks ω at
    # v_cruise/r_min (~0.7 rad/s here) for every tighter arc. Standard RPP does
    # the same, and only stops to spin once the carrot bearing exceeds
    # rotate_to_heading_min_angle. Holding that ω on a shallow hallway bend
    # yaws through the path and trips our rotate-to-heading. A saturated arc
    # instead closes the current bearing over about half a lookahead time.
    # An unsaturated arc is the pursuit geometry itself and stays as is:
    # capping it too halved the steering into every corner.
    # Rotate-in-place still handles a carrot past ``rotate_in_place_rad``.
    horizon_s = max(0.4, float(cfg.lookahead_time_s) * 0.5)
    w_track = abs(alpha) / horizon_s
    # The cap is a yaw rate, so it becomes a curvature at the speed actually
    # driven. Obstacle slowing scales v after this and keeps the arc; a cap
    # taken at cruise turned that slow corner ~3× wider than intended.
    v_ref = max_linear
    if speed_mps is not None and math.isfinite(float(speed_mps)):
        floor = min(max_linear, max(float(cfg.regulated_min_speed_mps), 0.05))
        v_ref = max(floor, min(max_linear, abs(float(speed_mps))))
    if v_ref > 1e-6:
        kappa_cap = w_track / v_ref
        # Also drop a smoothed turn that has already passed the carrot.
        # Keeping that sign is how one saturated arc becomes the spin back.
        if (saturated and abs(kappa) > kappa_cap) or alpha * kappa < 0.0:
            sign = math.copysign(1.0, alpha if abs(alpha) > 1e-6 else kappa)
            kappa = sign * min(abs(kappa), kappa_cap)

    v = max_linear
    if abs(kappa) > 1e-6:
        radius = 1.0 / abs(kappa)
        if radius < cfg.regulated_min_radius_m:
            v *= radius / cfg.regulated_min_radius_m
    v = max(v, float(cfg.regulated_min_speed_mps), drivable_min_speed(kappa, cfg))
    v = min(max_linear, v)
    w = v * kappa
    if abs(w) > max_angular:
        # Keep the arc; give up speed rather than curvature.
        w = math.copysign(max_angular, w)
        v = max_angular / abs(kappa)
    v = max(v, motion.min_linear_mps)
    return keep_arc_drivable(DriveCommand(v, 0.0, w, False), cfg), False


def lookahead_pose(
    current: Pose2D,
    path: Path2D,
    *,
    lookahead_m: float,
    waypoint_tolerance_m: float,
) -> Tuple[Pose2D, int, bool]:
    """Return (target_pose, waypoint_index, is_final).

    Projects the robot onto the polyline (closest point on any segment), then
    walks ``lookahead_m`` forward along the path. Vertex-only projection fails
    on sparse Lazy Theta* paths (2–4 waypoints spanning meters).
    """
    del waypoint_tolerance_m  # kept for call-site compatibility
    pts = path.points
    if not pts:
        return current, 0, True
    if len(pts) == 1:
        return Pose2D(pts[0][0], pts[0][1], path.goal_theta), 0, True

    # Build cumulative lengths for walking from the closest projection.
    seg_lens = []
    cum = [0.0]
    for i in range(len(pts) - 1):
        L = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        seg_lens.append(L)
        cum.append(cum[-1] + L)
    total = cum[-1]
    if total < 1e-9:
        return Pose2D(pts[-1][0], pts[-1][1], path.goal_theta), len(pts) - 1, True

    _, _, seg_i, along = closest_point_on_path(current, path)
    target_along = min(total, along + max(lookahead_m, 0.05))

    # Walk to target_along.
    for i in range(len(pts) - 1):
        if cum[i + 1] + 1e-9 < target_along:
            continue
        seg = seg_lens[i]
        if seg < 1e-9:
            continue
        t = (target_along - cum[i]) / seg
        t = max(0.0, min(1.0, t))
        x = pts[i][0] + t * (pts[i + 1][0] - pts[i][0])
        y = pts[i][1] + t * (pts[i + 1][1] - pts[i][1])
        heading = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
        is_final = target_along >= total - 1e-6
        if is_final:
            return Pose2D(pts[-1][0], pts[-1][1], path.goal_theta), len(pts) - 1, True
        return Pose2D(x, y, heading), i, False

    return Pose2D(pts[-1][0], pts[-1][1], path.goal_theta), len(pts) - 1, True


def compute_follow_command(
    current: Pose2D,
    target: Pose2D,
    *,
    cfg: FollowerConfig,
    final_yaw: Optional[float] = None,
) -> DriveCommand:
    """One step toward ``target``: near-goal law if ``final_yaw`` else pursuit."""
    motion = cfg.motion
    dist = distance_m(current, target)
    heading_to_target = math.atan2(target.y - current.y, target.x - current.x)
    bearing = heading_error_rad(current.theta, heading_to_target)
    xy_tol = motion.xy_tolerance_m

    if final_yaw is not None:
        yaw_err = heading_error_rad(current.theta, final_yaw)
        if dist <= xy_tol and abs(yaw_err) <= motion.yaw_tolerance_rad:
            return DriveCommand(0.0, 0.0, 0.0, True)
        # Always use the near-goal law once we are pursuing the goal pose
        # (final_yaw set). Gating on 2× xy_tol left a dead band (~0.5–0.8 m)
        # where is_final still targets the goal but rotate_in_place commanded
        # ±max_vel_theta — classic near-goal butt-wiggle with vx=0.
        return _near_goal_command(
            yaw_err=yaw_err,
            bearing=bearing,
            dist=dist,
            motion=motion,
            spin_in_tolerance=cfg.goal_spin_in_tolerance,
        )

    # Intermediate pursuit target reached — not navigation complete.
    if dist <= xy_tol * 0.5:
        return DriveCommand(0.0, 0.0, 0.0, False)

    cmd, _rotating = pursuit_command(current, target, cfg=cfg)
    return apply_velocity_floor(cmd, motion)


# A sliding base heads for a point this far along the path, so it follows a
# bend in the last metre instead of cutting across it; the goal at the end.
_SLIDE_LOOKAHEAD_M = 0.3
# A slide is taken only with at least this much room along it; with less, the
# end of the path is driven as a differential base would (turn, drive, turn).
_SLIDE_MIN_FREE_M = 0.08
# Sideways offsets under this are ignored while the slide is mostly forward or
# back. In simulation with 2 cm of pose noise, the sideways part of a straight
# approach changed sign up to 14 times; on a four-wheel-steering base each one
# swings the wheels. The goal itself is still reached to within the 3 cm
# settle radius.
_SLIDE_DEADBAND_M = 0.02


def remaining_path_m(current: Pose2D, path: Path2D) -> float:
    """Distance left to the end of ``path`` from the point on it nearest ``current``."""
    if not path.points:
        return 0.0
    px, py, _seg, along = closest_point_on_path(current, path)
    return max(0.0, _path_length(path) - along) + math.hypot(
        current.x - px, current.y - py
    )


def slide_command(
    current: Pose2D,
    path: Path2D,
    *,
    cfg: FollowerConfig,
    prev_cmd: Optional[DriveCommand] = None,
) -> DriveCommand:
    """Drive the end of ``path`` sideways or diagonally, then turn to the goal heading.

    For a base that slides (``FollowerConfig.slides``). The body keeps its
    heading and moves toward a point a short way along the path (the goal
    itself at the end), slowing as it nears the goal; there it turns in place
    to the goal heading. Nothing turns while it slides on a ``crab`` base; an
    ``omni`` base turns toward the goal heading as it goes.

    Once turning at the goal, it keeps turning while it stays inside the goal
    tolerance: sliding back for a few centimetres of drift would swing a
    four-wheel-steering base's wheels twice for nothing.
    """
    motion = cfg.motion
    goal = Pose2D(path.points[-1][0], path.points[-1][1], path.goal_theta)
    dist = distance_m(current, goal)
    yaw_err = heading_error_rad(current.theta, path.goal_theta)
    xy_tol, yaw_tol = motion.xy_tolerance_m, motion.yaw_tolerance_rad
    if dist <= xy_tol and abs(yaw_err) <= yaw_tol:
        return DriveCommand(0.0, 0.0, 0.0, True)
    yaw_cap = min(0.40, motion.max_angular_rad_s)

    def _turn() -> DriveCommand:
        w = _clamp(yaw_err * 0.85, yaw_cap)
        if abs(yaw_err) > yaw_tol and abs(w) < 0.10:
            w = math.copysign(0.10, yaw_err)
        return DriveCommand(0.0, 0.0, w, False)

    turning = (
        prev_cmd is not None
        and not prev_cmd.done
        and math.hypot(prev_cmd.vx, prev_cmd.vy) < 1e-3
        and abs(prev_cmd.vtheta) > 0.05
    )
    if dist <= xy_settle_radius_m(xy_tol) or (
        turning and dist <= xy_tol and abs(yaw_err) > yaw_tol
    ):
        return _turn()

    target, _idx, _final = lookahead_pose(
        current,
        path,
        lookahead_m=_SLIDE_LOOKAHEAD_M,
        waypoint_tolerance_m=cfg.waypoint_tolerance_m,
    )
    dx, dy = target.x - current.x, target.y - current.y
    c, s = math.cos(current.theta), math.sin(current.theta)
    bx, by = c * dx + s * dy, -s * dx + c * dy
    if abs(by) < _SLIDE_DEADBAND_M < abs(bx):
        by = 0.0
    d = math.hypot(bx, by)
    if d < 1e-6:
        return _turn()
    # Slow down over the last stretch to the goal, as ``_close_xy`` does.
    speed = max(LIN_EPS_MPS, min(motion.max_linear_mps, 0.8 * dist))
    vx, vy = speed * bx / d, speed * by / d
    # Each axis within its own cap: forward speed and sideways speed.
    fit = 1.0
    if abs(vx) > motion.max_linear_mps > 0.0:
        fit = min(fit, motion.max_linear_mps / abs(vx))
    if abs(vy) > cfg.max_vel_y > 0.0:
        fit = min(fit, cfg.max_vel_y / abs(vy))
    vx, vy = vx * fit, vy * fit
    if math.hypot(vx, vy) < LIN_EPS_MPS:
        # Under the base deadband the command is dropped and nothing moves.
        grow = LIN_EPS_MPS / max(math.hypot(vx, vy), 1e-9)
        vx, vy = vx * grow, vy * grow
    w = _clamp(yaw_err * 0.85, yaw_cap) if cfg.kinematics == OMNI else 0.0
    return DriveCommand(vx, vy, w, False)


def _ackermann_goal_command(
    current: Pose2D,
    goal: Pose2D,
    *,
    cfg: FollowerConfig,
    rotate_active: bool,
    prev_cmd: Optional[DriveCommand],
    speed_mps: Optional[float],
    maneuver_active: bool = False,
) -> Tuple[DriveCommand, bool, bool]:
    """Car-like approach: pursue the goal point, then park.

    Returns ``(cmd, rotating, park)``. Farther than R_min out it drives
    pursuit at the goal point. Inside R_min (so the goal sits inside the
    maneuver search radius of 1.5·R_min) it sends turn intent with
    ``park=True``; the guard turns that into a reach-pose maneuver.
    """
    motion = cfg.motion
    dist = distance_m(current, goal)
    yaw_err = heading_error_rad(current.theta, goal.theta)
    if dist <= motion.xy_tolerance_m and abs(yaw_err) <= motion.yaw_tolerance_rad:
        return DriveCommand(0.0, 0.0, 0.0, True), False, False
    r = cfg.effective_min_turn_radius_m()
    # Hysteresis: a running plan can swing out farther than any fixed
    # distance (its search is bounded around its start, ~1.5·R), and a
    # translating command makes the guard cancel it. So park mode holds for
    # as long as the guard's maneuver runs, plus the 1.5·R band after it ends
    # (rotate_active is fed back from last tick; pursuit's own turn intent
    # also sets it, so parking can start from up to 1.5·R).
    leave = 1.5 * r if rotate_active else r
    if dist > leave and not maneuver_active:
        cmd, rotating = pursuit_command(
            current,
            Pose2D(goal.x, goal.y, 0.0),
            cfg=cfg,
            rotate_active=rotate_active,
            prev_cmd=prev_cmd,
            speed_mps=speed_mps,
        )
        return apply_velocity_floor(cmd, motion), rotating, False
    return DriveCommand(0.0, 0.0, math.copysign(0.3, yaw_err or 1.0), False), True, True


def compute_path_command(
    current: Pose2D,
    path: Path2D,
    *,
    cfg: FollowerConfig,
    scan: Optional[conv.LaserScan2D] = None,
    speed_mps: Optional[float] = None,
    local_view: Optional[LocalCostmapView] = None,
    local_planner: Optional[LocalPlannerConfig] = None,
    robot_radius_m: float = 0.22,
    spin_radius_m: Optional[float] = None,
    min_cmd_vel_x: float = 0.0,
    min_cmd_vel_theta: float = 0.0,
    local_planner_active: bool = False,
    prev_local_cmd: Optional[DriveCommand] = None,
    rotate_active: bool = False,
    prev_cmd: Optional[DriveCommand] = None,
    force_local_planner: bool = False,
    guard: Optional[FootprintGuard] = None,
    guard_extra_pts: Optional[np.ndarray] = None,
    scan_world_pts: Optional[np.ndarray] = None,
    allow_maneuver: bool = True,
) -> Tuple[DriveCommand, dict]:
    """One control step along ``path``.

    ``rotate_active`` is the rotate-to-heading state from the previous tick
    (``progress["rotate_to_heading"]``); feed it back for hysteresis.
    ``prev_cmd`` is the last command actually issued (curvature smoothing).
    ``force_local_planner`` lets DWA run with a large bearing error when the
    path is locally blocked — otherwise rotate-in-place spins forever while
    replans fail and the detour never starts.

    With ``guard`` (the rectangular footprint), the nominal command is shaped
    only by :class:`FootprintGuard` — the legacy lidar-cone / spin-gate /
    centerline hard-stop layers below are skipped.
    """
    guard_pts = None
    tight = False
    if guard is not None:
        guard_pts = obstacle_points(
            current,
            scan,
            local_view,
            radius_m=guard.cfg.obstacle_radius_m,
            extra=guard_extra_pts,
            scan_world_pts=scan_world_pts,
        )
        # Tight space (body within ~20 cm of something): track the path
        # closely. The long, deadbanded lookahead that calms open-floor
        # jitter leaves a 10 cm offset out of every bend — the whole margin
        # of a 0.9 m corridor for a 0.59 m robot.
        tight = guard.clearance(current, guard_pts) < _TIGHT_CLEARANCE_M
        if tight:
            cfg = replace(
                cfg,
                lookahead_m=_TIGHT_LOOKAHEAD_M,
                min_lookahead_m=_TIGHT_LOOKAHEAD_M,
                max_lookahead_m=_TIGHT_LOOKAHEAD_M + 0.2,
                crosstrack_deadband_m=0.01,
            )
    est_speed = cfg.motion.max_linear_mps * 0.5 if speed_mps is None else speed_mps
    goal_xy = Pose2D(path.points[-1][0], path.points[-1][1], 0.0)
    dist_goal = distance_m(current, goal_xy)
    if guard is not None and cfg.slides():
        slid = _slide_end_of_path(
            current,
            path,
            cfg=cfg,
            guard=guard,
            pts=guard_pts,
            scan=scan,
            local_view=local_view,
            dist_goal=dist_goal,
            prev_cmd=prev_cmd,
            allow_maneuver=allow_maneuver,
            tight=tight,
        )
        if slid is not None:
            return slid
    # Keep local planner off and use final-yaw pursuit for the whole approach.
    near_goal = dist_goal <= max(
        cfg.motion.xy_tolerance_m * 2.0,
        cfg.approach_dist_m * 2.0,
        0.8,
    )
    lookahead = _effective_lookahead(cfg, speed_mps=est_speed, near_goal=near_goal)
    target, idx, is_final = lookahead_pose(
        current,
        path,
        lookahead_m=lookahead,
        waypoint_tolerance_m=cfg.waypoint_tolerance_m,
    )
    bearing = heading_error_rad(
        current.theta, math.atan2(target.y - current.y, target.x - current.x)
    )
    crosstrack, _path_yaw = signed_crosstrack_m(current, path)
    rotating = False
    park_pose: Optional[Pose2D] = None

    local_active = False
    bearing_ok = abs(bearing) <= cfg.rotate_in_place_rad or force_local_planner
    if (
        guard is None
        and local_view is not None
        and local_planner is not None
        and not near_goal
        and bearing_ok
    ):
        local_cmd = compute_local_command(
            current,
            path,
            local_view,
            cfg=local_planner,
            max_vel_x=cfg.motion.max_linear_mps,
            max_vel_theta=cfg.motion.max_angular_rad_s,
            robot_radius_m=robot_radius_m,
            min_cmd_vel_x=min_cmd_vel_x,
            min_cmd_vel_theta=min_cmd_vel_theta,
            local_planner_active=local_planner_active or force_local_planner,
            prev_cmd=prev_local_cmd if local_planner_active else None,
        )
        if local_cmd is not None:
            cmd = local_cmd
            cmd = apply_velocity_floor(cmd, cfg.motion)
            local_active = True

    if not local_active:
        if (is_final or near_goal) and cfg.ackermann:
            goal = Pose2D(path.points[-1][0], path.points[-1][1], path.goal_theta)
            cmd, rotating, park = _ackermann_goal_command(
                current,
                goal,
                cfg=cfg,
                rotate_active=rotate_active,
                prev_cmd=prev_cmd,
                speed_mps=speed_mps,
                maneuver_active=guard is not None and guard.maneuver.active,
            )
            park_pose = goal if park else None
            bearing = heading_error_rad(current.theta, path.goal_theta)
        elif is_final or near_goal:
            goal = Pose2D(path.points[-1][0], path.points[-1][1], path.goal_theta)
            cmd = compute_follow_command(
                current, goal, cfg=cfg, final_yaw=path.goal_theta
            )
            bearing = heading_error_rad(current.theta, path.goal_theta)
        else:
            cmd, rotating = pursuit_command(
                current,
                target,
                cfg=cfg,
                rotate_active=rotate_active,
                prev_cmd=prev_cmd,
                speed_mps=speed_mps,
            )
            cmd = apply_velocity_floor(cmd, cfg.motion)

    if (
        guard is not None
        and local_active
        and abs(cmd.vx) < 0.02
        and abs(cmd.vtheta) < 0.05
        and not (is_final or near_goal)
    ):
        # DWA scores a circle against inflated costs; straddling a doorway
        # it finds no sample and returns zero. The footprint guard knows the
        # actual rectangle — hand it pursuit and let it pick the free arc.
        cmd, rotating = pursuit_command(
            current,
            target,
            cfg=cfg,
            rotate_active=rotate_active,
            prev_cmd=prev_cmd,
            speed_mps=speed_mps,
        )
        cmd = apply_velocity_floor(cmd, cfg.motion)
        local_active = False

    if guard is not None:
        return _guarded_command(
            current,
            path,
            cmd,
            guard=guard,
            cfg=cfg,
            scan=scan,
            local_view=local_view,
            target=target,
            dist_goal=dist_goal,
            local_active=local_active,
            prev_cmd=prev_cmd,
            pts=guard_pts,
            allow_maneuver=allow_maneuver,
            goal_pose=park_pose,
            meta={
                "tight": tight,
                "waypoint_index": idx,
                "is_final": is_final,
                "bearing_error_rad": bearing,
                "crosstrack_m": crosstrack,
                "lookahead_m": lookahead,
                "rotate_to_heading": rotating,
            },
        )

    obstacle_state = "clear"
    forward_clearance = math.inf
    # Inside the XY acceptance ball, reactive slow/stop fights the soft crawl
    # (scales vx under sanitizer lin_eps) and blocks the yaw handoff. Clearance
    # is still reported when we have a scan; we just don't reshape the cmd.
    apply_obstacle = (
        not local_active
        and cfg.obstacle is not None
        and cfg.obstacle.enabled
        and dist_goal > cfg.motion.xy_tolerance_m
    )
    if apply_obstacle:
        cmd, obstacle_state, forward_clearance = apply_obstacle_avoidance(
            cmd,
            scan,
            cfg.obstacle,
            max_angular_rad_s=cfg.motion.max_angular_rad_s,
            prefer_bearing_rad=bearing,
        )
        if not cmd.done and (cmd.vx != 0.0 or cmd.vtheta != 0.0):
            # Slow-down scaled vx; keep the arc drivable before the floor so a
            # 0.05 m/s crawl with 0.2 rad/s does not become a base-side spin.
            cmd = apply_velocity_floor(keep_arc_drivable(cmd, cfg), cfg.motion)
        elif (
            obstacle_state == "hold"
            and not near_goal
            and abs(bearing) >= cfg.rotate_exit_rad
        ):
            # Rotate-to-heading was zeroed by a turn-side flank inside stop
            # distance. Sitting forever with nose open (live rc18: hold,
            # fwd≈2 m, bearing≈±2 rad) never creates turn room — crawl if the
            # nose is clear, else reverse. True bumper collisions (inside
            # spin_collision_m) stay held.
            stop_m = float(cfg.obstacle.stop_distance_m)
            nose_m = max(0.05, float(cfg.obstacle.spin_collision_m))
            if math.isfinite(forward_clearance) and forward_clearance > stop_m:
                crawl = min(
                    max(float(cfg.motion.min_linear_mps), SPIN_VX_FLOOR_MPS),
                    float(cfg.motion.max_linear_mps),
                )
                cmd = DriveCommand(crawl, 0.0, 0.0, False)
                obstacle_state = "narrow"
            elif math.isfinite(forward_clearance) and forward_clearance > nose_m:
                rev = _try_narrow_reverse(
                    cfg,
                    scan,
                    robot_radius_m,
                    local_view=local_view,
                    current=current,
                )
                if rev is not None:
                    cmd = rev
                    obstacle_state = "narrow_reverse"
    elif local_active:
        obstacle_state = "local_planner"
        if scan is not None and cfg.obstacle is not None and cfg.obstacle.enabled:
            forward_clearance = forward_clearance_m(scan, cfg.obstacle)
    elif (
        cfg.obstacle is not None
        and cfg.obstacle.enabled
        and dist_goal <= cfg.motion.xy_tolerance_m
        and scan is not None
    ):
        forward_clearance = forward_clearance_m(scan, cfg.obstacle)
        obstacle_state = "clear"

    # Hard safety: never translate into the stop bubble — including during DWA.
    if (
        cfg.obstacle is not None
        and cfg.obstacle.enabled
        and scan is not None
        and cmd.vx > 1e-6
        and dist_goal > cfg.motion.xy_tolerance_m
    ):
        if not math.isfinite(forward_clearance):
            forward_clearance = forward_clearance_m(scan, cfg.obstacle)
        if forward_clearance <= cfg.obstacle.stop_distance_m:
            left = cone_min_range(scan, 0.0, cfg.obstacle.side_cone_rad)
            right = cone_min_range(scan, -cfg.obstacle.side_cone_rad, 0.0)
            direction = 1.0 if left >= right else -1.0
            if abs(bearing) >= math.radians(12.0):
                prefer_left = bearing > 0.0
                preferred = left if prefer_left else right
                if preferred >= cfg.obstacle.stop_distance_m:
                    direction = 1.0 if prefer_left else -1.0
            cmd = DriveCommand(
                0.0, 0.0, direction * cfg.motion.max_angular_rad_s, False
            )
            obstacle_state = "avoid"

    # Rotation gate. Driving clearance is the half-width, but turning in place
    # sweeps the half-diagonal, so there are gaps the robot fits through and
    # cannot spin inside. Rather than swing the corners into the walls, keep
    # translating straight and defer the turn until there is room for it.
    #
    # When already avoiding / holding (nose blocked), do **not** crawl forward
    # into the stop bubble — just freeze yaw if the spin disc is occupied.
    spin_radius = (
        float(spin_radius_m) if spin_radius_m is not None else float(robot_radius_m)
    )
    spin_blocked = False
    scan_spin_hit = (
        scan is not None and spin_clearance_m(scan) < spin_radius + SPIN_CLEAR_MARGIN_M
    )
    cost_spin_hit = (
        local_view is not None
        and spin_radius > float(robot_radius_m)
        and spin_disc_blocked(
            local_view,
            current.x,
            current.y,
            spin_radius_m=spin_radius,
            inscribed_radius_m=float(robot_radius_m),
        )
    )
    if (
        not near_goal
        and spin_radius > float(robot_radius_m)
        and abs(cmd.vx) < 0.02
        and abs(cmd.vtheta) > 0.05
        and (scan_spin_hit or cost_spin_hit)
    ):
        spin_blocked = True
        if obstacle_state in ("clear", "slow"):
            # Scan-only pinch: translate straight until there is room to spin.
            # Costmap disc hit: prefer reverse only when a short reverse is
            # actually clear; otherwise crawl if the drive corridor is open
            # (fits-through gap). Sitting at cmd=0 with reverse refused was
            # the rc17 "stuck between two objects" deadlock.
            if cost_spin_hit:
                rev = _try_narrow_reverse(
                    cfg,
                    scan,
                    robot_radius_m,
                    local_view=local_view,
                    current=current,
                )
                if rev is not None:
                    cmd = rev
                    obstacle_state = "narrow_reverse"
                else:
                    crawl = min(
                        max(float(cfg.motion.min_linear_mps), SPIN_VX_FLOOR_MPS),
                        float(cfg.motion.max_linear_mps),
                    )
                    cmd = DriveCommand(crawl, 0.0, 0.0, False)
                    obstacle_state = "narrow"
            else:
                crawl = min(
                    max(float(cfg.motion.min_linear_mps), SPIN_VX_FLOOR_MPS),
                    float(cfg.motion.max_linear_mps),
                )
                cmd = DriveCommand(crawl, 0.0, 0.0, False)
                obstacle_state = "narrow"
        else:
            # Squeeze / avoid / hold: spinning swings the bumper into the
            # pinch. Prefer a short reverse when the rear is open so wait/
            # replan is not a deadlock; otherwise crawl when the nose cone
            # is still open (fits-through gap — full stop here was the
            # rc21 "spin_blocked + cmd=0" freeze with path_cost=0).
            rev = _try_narrow_reverse(
                cfg,
                scan,
                robot_radius_m,
                local_view=local_view,
                current=current,
            )
            if rev is not None:
                cmd = rev
                obstacle_state = "narrow_reverse"
            else:
                nose_open = True
                if (
                    cfg.obstacle is not None
                    and cfg.obstacle.enabled
                    and scan is not None
                ):
                    half = float(cfg.obstacle.front_cone_half_rad)
                    nose = cone_min_range(scan, -half, half)
                    nose_open = (not math.isfinite(nose)) or nose > float(
                        cfg.obstacle.stop_distance_m
                    )
                if nose_open:
                    crawl = min(
                        max(float(cfg.motion.min_linear_mps), SPIN_VX_FLOOR_MPS),
                        float(cfg.motion.max_linear_mps),
                    )
                    cmd = DriveCommand(crawl, 0.0, 0.0, False)
                    obstacle_state = "narrow"
                else:
                    cmd = DriveCommand(0.0, 0.0, 0.0, False)

    # Costmap hard stop: lidar cone can look clear while the robot is already
    # driving into an inflated blob beside the nose (or while misaligned). If
    # the next ~stop_distance along the commanded heading is inscribed, freeze
    # translation.
    #
    # Also freeze when the *current* cell is already inscribed/lethal. Local
    # costs are footprint-inflated, so that means the body overlaps an
    # obstacle even if the path centerline (and lidar nose cone) still look
    # clear — the usual way we drift off-path into a blob and then stall.
    # Never invent a spin here: rotating in-lethal was swinging the corner
    # into the thing we already overlapped ("squeezed past then rotated in").
    if local_view is not None and dist_goal > cfg.motion.xy_tolerance_m:
        from ..planning.costmap import is_hard
        from ..planning.local_costmap import max_cost_along_segment

        pose_cost = int(local_view.cost_at_world(current.x, current.y))
        if is_hard(pose_cost):
            # Contradiction with spin-gate reverse: sitting in inflation used
            # to full-stop with no escape while path_cost_ahead stayed 0.
            rev = _try_narrow_reverse(
                cfg,
                scan,
                robot_radius_m,
                local_view=local_view,
                current=current,
            )
            if rev is not None:
                cmd = rev
                obstacle_state = "narrow_reverse"
                spin_blocked = False
            else:
                cmd = DriveCommand(0.0, 0.0, 0.0, False)
                obstacle_state = "in_lethal"
                # Keep spin_blocked so wait / recovery can still try reverse.
                spin_blocked = True
        elif cmd.vx > 1e-6:
            stop_m = (
                float(cfg.obstacle.stop_distance_m)
                if cfg.obstacle is not None and cfg.obstacle.enabled
                else max(0.35, float(robot_radius_m) + 0.1)
            )
            hx = current.x + math.cos(current.theta) * stop_m
            hy = current.y + math.sin(current.theta) * stop_m
            ahead = max_cost_along_segment(local_view, current.x, current.y, hx, hy)
            from ..planning.costmap import LETHAL

            nose_m = float("inf")
            nose_open = True
            slow_m = stop_m + 0.35
            if cfg.obstacle is not None and cfg.obstacle.enabled and scan is not None:
                half = float(cfg.obstacle.front_cone_half_rad)
                nose_m = cone_min_range(scan, -half, half)
                stop_lim = float(cfg.obstacle.stop_distance_m)
                slow_m = float(cfg.obstacle.slow_distance_m)
                nose_open = (not math.isfinite(nose_m)) or nose_m > stop_lim
            # Roomy lidar + inscribed (not lethal) along heading: C-space wall
            # pinch. Crawl with pursuit yaw — reverse here was doorway pecking.
            # When lidar already sees something inside slow range, keep the
            # reverse / freeze path (real blob the costmap also marked).
            roomy_nose = nose_open and (
                (not math.isfinite(nose_m)) or float(nose_m) >= float(slow_m)
            )
            if roomy_nose and is_hard(ahead) and int(ahead) < int(LETHAL):
                crawl = min(
                    max(float(cfg.motion.min_linear_mps), SPIN_VX_FLOOR_MPS),
                    float(cfg.motion.max_linear_mps),
                )
                cmd = DriveCommand(crawl, 0.0, cmd.vtheta, False)
                obstacle_state = "narrow"
            elif is_hard(ahead):
                # Freeze translation. Keep an existing yaw command only when
                # the spin disc is clear; otherwise reverse when the rear is
                # open (do not invent a freer-flank spin into a shoulder
                # obstacle, and do not deadlock at cmd=0 — the rc14 live
                # stall was forward DWA/pursuit into an inscribed blob with
                # lidar nose clear, which skipped the vx≈0 spin-gate reverse).
                keep_yaw = abs(cmd.vtheta) > 1e-6
                disc_hit = bool(
                    spin_radius > float(robot_radius_m)
                    and (scan_spin_hit or cost_spin_hit)
                )
                if keep_yaw and disc_hit:
                    keep_yaw = False
                if disc_hit:
                    spin_blocked = True
                if keep_yaw:
                    cmd = DriveCommand(0.0, 0.0, cmd.vtheta, False)
                    obstacle_state = "avoid"
                else:
                    # Translation blocked into an inscribed blob. Prefer reverse
                    # whenever the rear is open — not only when the spin disc
                    # is also hit. Live rc26: aligned, disc clear, rear open,
                    # hard-stop sat at cmd=0 forever (avoid, spin_blocked=false).
                    rev = _try_narrow_reverse(
                        cfg,
                        scan,
                        robot_radius_m,
                        local_view=local_view,
                        current=current,
                    )
                    if rev is not None:
                        cmd = rev
                        obstacle_state = "narrow_reverse"
                    elif nose_open:
                        crawl = min(
                            max(float(cfg.motion.min_linear_mps), SPIN_VX_FLOOR_MPS),
                            float(cfg.motion.max_linear_mps),
                        )
                        cmd = DriveCommand(crawl, 0.0, 0.0, False)
                        obstacle_state = "narrow"
                    else:
                        cmd = DriveCommand(0.0, 0.0, 0.0, False)
                        obstacle_state = "avoid"

    progress = {
        "waypoint_index": idx,
        "is_final": is_final,
        "local_planner": local_active,
        "distance_remaining_m": distance_m(
            current, Pose2D(path.points[-1][0], path.points[-1][1], 0.0)
        ),
        "path_length_m": _path_length(path),
        "obstacle": obstacle_state,
        "spin_blocked": spin_blocked,
        "forward_clearance_m": None
        if math.isinf(forward_clearance)
        else forward_clearance,
        "bearing_error_rad": bearing,
        "crosstrack_m": crosstrack,
        "lookahead_m": lookahead,
        "rotate_to_heading": rotating,
        "cmd_vx_mps": cmd.vx,
        "cmd_vy_mps": cmd.vy,
        "cmd_vtheta_rad_s": cmd.vtheta,
        "pose_cost": (
            int(local_view.cost_at_world(current.x, current.y))
            if local_view is not None
            else None
        ),
    }
    return cmd, progress


_TIGHT_CLEARANCE_M = 0.20
_TIGHT_LOOKAHEAD_M = 0.6


def _slide_end_of_path(
    current: Pose2D,
    path: Path2D,
    *,
    cfg: FollowerConfig,
    guard: FootprintGuard,
    pts,
    scan: Optional[conv.LaserScan2D],
    local_view: Optional[LocalCostmapView],
    dist_goal: float,
    prev_cmd: Optional[DriveCommand],
    allow_maneuver: bool,
    tight: bool,
) -> Optional[Tuple[DriveCommand, dict]]:
    """``slide_command`` for the end of the path, or None to drive it normally.

    None outside the last ``slide_max_m``, while a maneuver is under way (it
    finishes first), and when the slide has no room: then this tick is driven
    as a differential base would drive it.
    """
    maneuver = guard.maneuver
    if maneuver.active or maneuver.searching or maneuver.holding:
        return None
    if remaining_path_m(current, path) > cfg.slide_max_m:
        return None
    cmd = slide_command(current, path, cfg=cfg, prev_cmd=prev_cmd)
    if not cmd.done and math.hypot(cmd.vx, cmd.vy) > 1e-6:
        horizon = max(
            0.1, min(guard.cfg.horizon_m, dist_goal + guard.cfg.stop_gap_m + 0.05)
        )
        free = guard.free_distance(current, cmd.vx, cmd.vtheta, pts, horizon, vy=cmd.vy)
        if free < min(_SLIDE_MIN_FREE_M, horizon):
            return None
    goal = Pose2D(path.points[-1][0], path.points[-1][1], path.goal_theta)
    crosstrack, _path_yaw = signed_crosstrack_m(current, path)
    return _guarded_command(
        current,
        path,
        cmd,
        guard=guard,
        cfg=cfg,
        scan=scan,
        local_view=local_view,
        target=goal,
        dist_goal=dist_goal,
        local_active=False,
        prev_cmd=prev_cmd,
        pts=pts,
        allow_maneuver=allow_maneuver,
        meta={
            "tight": tight,
            "waypoint_index": len(path.points) - 1,
            "is_final": True,
            "bearing_error_rad": heading_error_rad(current.theta, path.goal_theta),
            "crosstrack_m": crosstrack,
            "lookahead_m": _SLIDE_LOOKAHEAD_M,
            "rotate_to_heading": False,
            "slide": True,
        },
    )


# Guard outcome → progress["obstacle"] (supervisor vocabulary).
_GUARD_STATE = {
    "clear": "clear",
    "slow": "slow",
    "steer": "narrow",
    "maneuver": "maneuver",
    "rotate": "avoid",
    "blocked": "avoid",
}


def _guarded_command(
    current: Pose2D,
    path: Path2D,
    cmd: DriveCommand,
    *,
    guard: FootprintGuard,
    cfg: FollowerConfig,
    scan: Optional[conv.LaserScan2D],
    local_view: Optional[LocalCostmapView],
    target: Pose2D,
    dist_goal: float,
    local_active: bool,
    prev_cmd: Optional[DriveCommand],
    pts,
    meta: dict,
    allow_maneuver: bool = True,
    goal_pose: Optional[Pose2D] = None,
) -> Tuple[DriveCommand, dict]:
    obstacle_on = cfg.obstacle is not None and cfg.obstacle.enabled
    straight = guard.free_distance(current, 0.2, 0.0, pts, 2.0)
    forward_clearance = (
        None if not math.isfinite(straight) else straight + guard.cfg.length_m / 2.0
    )
    spin_blocked = False
    if obstacle_on and scan is None:
        # No fresh ranges: do not keep the last yaw. A frozen scan plus a
        # spin is how the corner of the footprint meets the wall.
        cmd = DriveCommand(0.0, 0.0, 0.0, cmd.done)
        state = "no_scan"
    else:
        in_tolerance = dist_goal <= cfg.motion.xy_tolerance_m
        prefer = 0.0
        if prev_cmd is not None and abs(prev_cmd.vtheta) > 0.05:
            prefer = math.copysign(1.0, prev_cmd.vtheta)
        res = guard.guard(
            current,
            cmd.vx,
            cmd.vtheta,
            pts,
            target=target,
            max_dist_m=dist_goal,
            prefer_sign=prefer,
            allow_steer=not in_tolerance,
            plan=True,
            maneuver_ok=allow_maneuver,
            vy=cmd.vy,
            goal_pose=goal_pose,
        )
        spin_blocked = res.rotation_blocked
        state = _GUARD_STATE[res.state]
        if local_active and state in ("clear", "slow"):
            state = "local_planner"
        cmd = DriveCommand(res.vx, res.vy, res.vtheta, cmd.done)
    progress = {
        **meta,
        "local_planner": local_active,
        "distance_remaining_m": distance_m(
            current, Pose2D(path.points[-1][0], path.points[-1][1], 0.0)
        ),
        "path_length_m": _path_length(path),
        "obstacle": state,
        "spin_blocked": spin_blocked,
        "forward_clearance_m": forward_clearance,
        "cmd_vx_mps": cmd.vx,
        "cmd_vy_mps": cmd.vy,
        "cmd_vtheta_rad_s": cmd.vtheta,
        "pose_cost": (
            int(local_view.cost_at_world(current.x, current.y))
            if local_view is not None
            else None
        ),
    }
    return cmd, progress
