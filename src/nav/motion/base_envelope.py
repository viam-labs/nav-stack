"""Base deadband / crawl envelope shared by drive, guard, and recoveries.

``ViamWorldIO`` snaps speeds below these floors to zero (and turns a tiny
``vx`` plus large ``vθ`` into a pure spin). Every layer that shapes a twist
must use the same numbers, or a command that looks nonzero never reaches
the wheels and the bumper stays put.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from .simple_motion import DriveCommand

# Snap thresholds in ``sanitize_base_cmd``.
LIN_EPS_MPS = 0.05
ANG_EPS_RAD_S = 0.08
# Below this linear speed with |vθ| above SPIN_W_CAP, the base drops vx.
SPIN_VX_FLOOR_MPS = 0.12
SPIN_W_CAP_RAD_S = 0.25
# Safe crawl that clears SPIN_VX_FLOOR so an arc is not turned into a spin.
CRAWL_FLOOR_MPS = 0.125
# Yaw used when a forward crawl into a blocked nose would be dropped.
BLOCKED_NOSE_TURN_RAD_S = 0.4


def twist_reaches_base(vx: float, vtheta: float, vy: float = 0.0) -> bool:
    """False when the base driver will drop the whole twist."""
    return math.hypot(vx, vy) >= LIN_EPS_MPS or abs(vtheta) >= ANG_EPS_RAD_S


def limit_to_turn_radius(
    vx: float, vy: float, vtheta: float, *, min_turn_radius_m: Optional[float]
) -> Tuple[float, float, float]:
    """What a car-like base can drive: no spin, no strafe, |ω| ≤ |v| / R.

    Identity when ``min_turn_radius_m`` is None. There is no yaw deadband:
    an Ackermann driver only uses ω/v as a steering angle, so a slow arc's
    small ω is still a full-lock turn, not noise.
    """
    if min_turn_radius_m is None:
        return vx, vy, vtheta
    if abs(vx) < LIN_EPS_MPS:
        return 0.0, 0.0, 0.0
    w_max = abs(vx) / float(min_turn_radius_m)
    return vx, 0.0, max(-w_max, min(w_max, vtheta))


def sanitize_base_cmd(
    vx: float, vy: float, vtheta: float, *, min_turn_radius_m: Optional[float] = None
) -> Tuple[float, float, float]:
    """Snap sub-deadband speeds to zero so wheeled bases do not reject RPM.

    Forward and sideways speed are one velocity: under the deadband together
    they are dropped together, and above it both are kept, so a diagonal
    slide is not cut down to a sideways one.

    Diff-drive with tiny ``vx`` + large ``vtheta`` also drives one wheel
    through ~0 RPM — prefer pure spin in that case. With a turning radius
    (car-like base) the car limits apply instead; see ``limit_to_turn_radius``.
    """
    if min_turn_radius_m is not None:
        return limit_to_turn_radius(vx, vy, vtheta, min_turn_radius_m=min_turn_radius_m)
    if math.hypot(vx, vy) < LIN_EPS_MPS:
        vx = vy = 0.0
    if abs(vtheta) < ANG_EPS_RAD_S:
        vtheta = 0.0
    if (
        vy == 0.0
        and vx != 0.0
        and abs(vx) < SPIN_VX_FLOOR_MPS
        and abs(vtheta) > SPIN_W_CAP_RAD_S
    ):
        vx = 0.0
    return vx, vy, vtheta


def fit_kinematics(cmd: DriveCommand, kinematics: str) -> DriveCommand:
    """The command as the base can drive it (``config.KINEMATICS``).

    A ``differential`` base never moves sideways. A ``crab`` base cannot turn
    while it slides: a sideways command stops the turn (stopping is always
    safe; the turn's own ramp-down would otherwise overlap the slide's
    ramp-up for a few ticks). An ``omni`` base takes any mix.
    """
    if cmd.done or cmd.vy == 0.0:
        return cmd
    if kinematics == "omni":
        return cmd
    if kinematics == "crab":
        if cmd.vtheta == 0.0:
            return cmd
        return DriveCommand(cmd.vx, cmd.vy, 0.0, cmd.done)
    return DriveCommand(cmd.vx, 0.0, cmd.vtheta, cmd.done)


def keep_arc_inside_envelope(
    vx: float,
    vtheta: float,
    *,
    spin_vx_floor: float = CRAWL_FLOOR_MPS,
    min_turn_radius_m: Optional[float] = None,
) -> Tuple[float, float]:
    """Cap yaw on a slow arc so the sanitizer does not convert it to a spin."""
    if min_turn_radius_m is not None:
        w_max = abs(vx) / float(min_turn_radius_m)
        return vx, max(-w_max, min(w_max, vtheta))
    if 0.0 < abs(vx) < spin_vx_floor and abs(vtheta) > SPIN_W_CAP_RAD_S:
        vtheta = math.copysign(SPIN_W_CAP_RAD_S, vtheta)
    return vx, vtheta


def lift_sub_deadband(
    cmd: DriveCommand,
    *,
    forward_clearance_m: Optional[float] = None,
    body_length_m: Optional[float] = None,
    min_turn_radius_m: Optional[float] = None,
) -> DriveCommand:
    """Make a nonzero twist survive ``sanitize_base_cmd``.

    A reverse of a few cm/s is what the cart was publishing while
    ``last_drive`` stayed zero. Raise that reverse to a backup-scale crawl.
    A tiny forward command into a blocked nose is a stop, not a crawl.
    A forward arc whose yaw the base will drop is a straight drive into
    the bumper — turn in place instead.
    With ``min_turn_radius_m`` (car-like base) it never substitutes a spin: a
    forward arc keeps its yaw (no yaw deadband on that path), a tiny reverse
    is lifted straight, and anything else under the deadband stops.
    """
    if min_turn_radius_m is not None:
        if cmd.done or abs(cmd.vx) >= LIN_EPS_MPS:
            return cmd
        if cmd.vx < -1e-6:
            return DriveCommand(-max(0.10, abs(cmd.vx)), 0.0, 0.0, False)
        if abs(cmd.vx) < 1e-6 and abs(cmd.vtheta) < 1e-6:
            return cmd
        return DriveCommand(0.0, 0.0, 0.0, False)
    if (
        not cmd.done
        and cmd.vx > LIN_EPS_MPS
        and 0.0 < abs(cmd.vtheta) < ANG_EPS_RAD_S
        and body_length_m is not None
        and forward_clearance_m is not None
        and forward_clearance_m <= body_length_m / 2.0 + 0.08
    ):
        return DriveCommand(
            0.0, 0.0, math.copysign(BLOCKED_NOSE_TURN_RAD_S, cmd.vtheta), False
        )

    if cmd.done or twist_reaches_base(cmd.vx, cmd.vtheta, cmd.vy):
        return cmd
    if abs(cmd.vx) < 1e-6 and abs(cmd.vtheta) < 1e-6:
        return cmd
    if cmd.vx > 1e-6:
        return DriveCommand(0.0, 0.0, 0.0, False)
    if cmd.vx < -1e-6:
        return DriveCommand(-max(0.10, abs(cmd.vx), LIN_EPS_MPS), 0.0, 0.0, False)
    return DriveCommand(
        0.0,
        0.0,
        math.copysign(max(ANG_EPS_RAD_S, abs(cmd.vtheta)), cmd.vtheta),
        False,
    )


# Aliases kept for call sites that used the footprint_guard names.
BASE_LIN_EPS_MPS = LIN_EPS_MPS
BASE_ANG_EPS_RAD_S = ANG_EPS_RAD_S
