"""Turn in place harder when the base does not turn, and give up when it never does.

An AgiBot X2 hardly turns from a standstill below about 0.55-0.6 rad/s, and
how much it needs varies. Commanded 0.6 rad/s, one stood for over 90 s with
its heading unchanged while nav kept asking: the stall watch restarts its own
timer whenever the nose is clear, so an in-place turn that never happens was
never noticed.

The X2 also stalls when told to turn in place straight out of walking, or
partway through a turn, while it turns reliably once it has stood still for a
moment (its controller is back in its standing mode about 1.5 s after the last
command). Two settings serve that: ``pivot_settle_s`` stands the base still
before an in-place turn that follows driving, and ``turn_restart_pause_s`` is
how long a stalled turn stands still before it is started again.

This watches only in-place turns (the command turns, the base does not
translate). When the heading has moved less than ``_MIN_TURN_RAD`` in the
commanded direction in ``_WINDOW_S``, the turn is asked for again
``_STEP_RAD_S`` faster, up to the configured top turn rate. At the top rate it
stops the base for ``turn_restart_pause_s`` and starts the turn again, up to
``turn_restarts`` times. If none of that turns the body, the goal fails with a
message saying so, instead of the robot standing there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from viam.logging import getLogger

from ...geom import conversions as conv
from ..motion.simple_motion import DriveCommand

LOGGER = getLogger(__name__)

if TYPE_CHECKING:
    from .goal_episode import GoalEpisode
    from .sense_tick import TickContext
    from .supervisor import NavSupervisor


# Long enough for a walking base to start stepping (an X2 turning at 29°/s
# from standing had turned 32° after 3.1 s), short enough not to stand long.
_WINDOW_S = 2.5
# Less than this in a window is no turn: a torso sways a few degrees.
_MIN_TURN_RAD = math.radians(4.0)
# Each stalled window asks this much faster.
_STEP_RAD_S = 0.15
# Defaults when the supervisor does not carry the settings.
_RESTART_PAUSE_S = 2.0
_RESTARTS = 3
# Linear speed below this is an in-place turn (as the stall watch counts it).
_TRANSLATING_MPS = 0.05
# Turn rate below this is not a turn.
_TURNING_RAD_S = 0.08


@dataclass
class TurnStall:
    """In-place turn watch for one goal."""

    sign: int = 0
    started_at: Optional[float] = None
    start_theta: float = 0.0
    boost_rad_s: float = 0.0
    restarts: int = 0
    pause_until: Optional[float] = None
    settle_until: Optional[float] = None
    stalls: int = 0
    settles: int = 0
    # Last tick the command translated the base; kept across turns.
    moved_at: Optional[float] = None

    def clear(self) -> None:
        self.sign = 0
        self.started_at = None
        self.boost_rad_s = 0.0
        self.restarts = 0
        self.pause_until = None
        self.settle_until = None

    def status(self) -> dict:
        return {
            "boost_rad_s": round(self.boost_rad_s, 3),
            "restarts": self.restarts,
            "stalls": self.stalls,
            "settles": self.settles,
            "paused": self.pause_until is not None,
            "settling": self.settle_until is not None,
        }


@dataclass
class TurnStallResult:
    abort: bool = False


def _translating(cmd: DriveCommand) -> bool:
    return math.hypot(float(cmd.vx), float(cmd.vy)) >= _TRANSLATING_MPS


def _in_place_turn(cmd: DriveCommand) -> bool:
    return abs(float(cmd.vtheta)) >= _TURNING_RAD_S and not _translating(cmd)


def _setting(nav: "NavSupervisor", name: str, default: float) -> float:
    value = getattr(nav, name, default)
    return float(value) if isinstance(value, (int, float)) else float(default)


def _hold_still(nav: "NavSupervisor", tick: "TickContext", watch: TurnStall) -> None:
    tick.cmd = DriveCommand(0.0, 0.0, 0.0, tick.cmd.done)
    _publish(nav, tick, watch)


def run_turn_stall(
    nav: "NavSupervisor",
    ep: "GoalEpisode",
    tick: "TickContext",
) -> TurnStallResult:
    """Settle, boost, restart or fail an in-place turn that is not turning the body."""
    watch: TurnStall = ep.turn_stall
    cmd = tick.cmd
    now = float(tick.now)
    if tick.loc_hold_motion or not _in_place_turn(cmd):
        if _translating(cmd):
            watch.moved_at = now
        watch.clear()
        return TurnStallResult()
    sign = 1 if cmd.vtheta > 0 else -1
    theta = float(tick.pose.theta)
    if watch.started_at is None or sign != watch.sign:
        starting = watch.started_at is None
        watch.clear()
        watch.sign = sign
        watch.started_at = now
        watch.start_theta = theta
        settle = _setting(nav, "_pivot_settle_s", 0.0)
        if (
            starting
            and settle > 0.0
            and watch.moved_at is not None
            and now - watch.moved_at < settle
        ):
            watch.settle_until = watch.moved_at + settle
            watch.settles += 1
    top = max(
        abs(float(cmd.vtheta)),
        float(nav._follower.motion.max_angular_rad_s),  # noqa: SLF001
    )

    if watch.settle_until is not None:
        if now < watch.settle_until:
            _hold_still(nav, tick, watch)
            return TurnStallResult()
        watch.settle_until = None
        watch.started_at = now
        watch.start_theta = theta

    if watch.pause_until is not None:
        if now < watch.pause_until:
            _hold_still(nav, tick, watch)
            return TurnStallResult()
        watch.pause_until = None
        watch.started_at = now
        watch.start_theta = theta

    # Only heading change the way the turn goes counts: a walking base rocks
    # back and forth when it stops and starts.
    turned = sign * conv.normalize_angle(theta - watch.start_theta)
    if turned >= _MIN_TURN_RAD:
        # Turning: keep the rate that got it going, watch the next stretch.
        watch.started_at = now
        watch.start_theta = theta
    elif now - watch.started_at >= _WINDOW_S:
        watch.stalls += 1
        asked = min(top, abs(float(cmd.vtheta)) + watch.boost_rad_s)
        max_restarts = int(_setting(nav, "_turn_restarts", _RESTARTS))
        pause = _setting(nav, "_turn_restart_pause_s", _RESTART_PAUSE_S)
        if asked < top - 1e-6:
            watch.boost_rad_s = min(
                top - abs(float(cmd.vtheta)), watch.boost_rad_s + _STEP_RAD_S
            )
            LOGGER.info(
                f"in-place turn at {math.degrees(asked):.0f} deg/s did not turn "
                f"the base in {_WINDOW_S:.1f} s; asking "
                f"{math.degrees(min(top, abs(cmd.vtheta) + watch.boost_rad_s)):.0f} deg/s"
            )
        elif watch.restarts < max_restarts:
            watch.restarts += 1
            watch.pause_until = now + pause
            LOGGER.info(
                f"in-place turn at {math.degrees(asked):.0f} deg/s did not turn "
                f"the base; standing still {pause:.1f} s and starting the turn "
                f"again ({watch.restarts} of {max_restarts})"
            )
            nav._world.stop()  # noqa: SLF001
            nav._note_base_stopped()  # noqa: SLF001
            _hold_still(nav, tick, watch)
            return TurnStallResult()
        else:
            nav._world.stop()  # noqa: SLF001
            nav._note_base_stopped()  # noqa: SLF001
            msg = (
                f"the base did not turn: commanded an in-place turn up to "
                f"{math.degrees(top):.0f} deg/s, and it turned "
                f"{round(math.degrees(turned), 1) + 0.0:.1f} deg that way in "
                f"{now - watch.started_at:.1f} s after {watch.restarts} restart(s) "
                "(raise min_cmd_vel_theta or builtin.turn_restart_pause_s, "
                "or check the base)"
            )
            LOGGER.warning(msg)
            nav._set_status(state="failed", active=False, error_msg=msg)  # noqa: SLF001
            return TurnStallResult(abort=True)
        watch.started_at = now
        watch.start_theta = theta

    if watch.boost_rad_s > 0.0:
        boosted = min(top, abs(float(cmd.vtheta)) + watch.boost_rad_s)
        tick.cmd = DriveCommand(cmd.vx, cmd.vy, sign * boosted, cmd.done)
        _publish(nav, tick, watch)
    return TurnStallResult()


def _publish(nav: "NavSupervisor", tick: "TickContext", watch: TurnStall) -> None:
    progress = dict(tick.progress)
    progress["cmd_vtheta_rad_s"] = float(tick.cmd.vtheta)
    progress["turn_stall"] = watch.status()
    tick.progress = progress
    status = getattr(nav, "_status", None)
    current = getattr(status, "progress", None)
    merged = dict(current) if isinstance(current, dict) else {}
    merged["cmd_vtheta_rad_s"] = float(tick.cmd.vtheta)
    merged["turn_stall"] = watch.status()
    nav._set_status(progress=merged)  # noqa: SLF001
