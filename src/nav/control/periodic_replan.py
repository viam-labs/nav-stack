"""Periodic / pose-jump / oscillation replan decision for one tick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..motion.simple_motion import distance_m
from ..planning.local_costmap import live_obstacle_on_route, room_beside_route
from ..planning.planner import path_blocked, path_blocked_on_costmap
from .escape import IDLE
from .replan_controller import apply_periodic_replan

if TYPE_CHECKING:
    from .goal_episode import GoalEpisode
    from .sense_tick import TickContext
    from .supervisor import NavSupervisor


# How far along the route we look for a live obstacle. The local costmap reaches about this far.
LIVE_ROUTE_AHEAD_M = 2.0
# A person walking across the route is gone within this long, and is no reason to leave it.
LIVE_ROUTE_PERSIST_S = 1.0
# Each replan stops the base, so after this many find no better route we stop asking until the
# route clears.
LIVE_ROUTE_REPLAN_TRIES = 3


@dataclass
class PeriodicReplanResult:
    abort: bool = False


def _driving_normally(ep: "GoalEpisode", tick: "TickContext") -> bool:
    """Whether the robot is following its path, not blocked and not partway through a recovery."""
    return (
        not tick.local_blocked
        and not tick.waiting_for_clear
        and not tick.loc_hold_motion
        and tick.corridor_yaw is None
        and ep.corridor_heading is None
        and not ep.backup_active
        and ep.escape_m.mode == IDLE
        and str(tick.progress.get("obstacle") or "") in ("", "clear", "narrow", "avoid")
    )


def _live_route_replan_due(
    nav: "NavSupervisor",
    ep: "GoalEpisode",
    tick: "TickContext",
    static_occ,
    static_costs,
) -> bool:
    """Whether to look for a route around a live obstacle the saved map lacks.

    The blocked check only fires on a lidar hit lying on the path's centerline, and a clear nose
    holds off a replan. A path that passes within the body's clearance of something new misses
    both, so the robot keeps a route it cannot follow and steers around by reflex. Here we ask
    for a replan once such an obstacle has stayed on the route.

    Each replan stops the base, so we only ask where one can help: the robot is driving normally,
    since a blocked robot and every recovery already replan for themselves, and the saved map has
    room to one side of the route, since in a doorway there is no other way past. We also give up
    after a few tries.
    """
    at = None
    if (
        tick.local_view is not None
        and not tick.map_untrusted
        and static_occ is not None
        and static_costs is not None
    ):
        at = live_obstacle_on_route(
            tick.local_view,
            static_occ,
            static_costs,
            tick.path,
            tick.pose,
            ahead_m=LIVE_ROUTE_AHEAD_M,
            radius_m=nav._robot_radius,  # noqa: SLF001
        )
    if at is None:
        ep.live_route_blocked_since = None
        ep.live_route_replan_fails = 0
        return False
    if ep.live_route_blocked_since is None:
        ep.live_route_blocked_since = tick.now
    if tick.now - ep.live_route_blocked_since < LIVE_ROUTE_PERSIST_S:
        return False
    if ep.live_route_replan_fails >= LIVE_ROUTE_REPLAN_TRIES:
        return False
    if not _driving_normally(ep, tick):
        return False
    # passing the obstacle on its far side moves the robot's center up to two clearances over
    if not room_beside_route(
        static_occ,
        static_costs,
        *at,
        reach_m=2.0 * nav._robot_radius,  # noqa: SLF001
    ):
        return False
    wait_s = nav._replan_period * (2.0**ep.live_route_replan_fails)  # noqa: SLF001
    return tick.now - ep.last_live_route_replan_at >= wait_s


def run_periodic_replan(
    nav: "NavSupervisor",
    ep: "GoalEpisode",
    tick: "TickContext",
) -> PeriodicReplanResult:
    """Track vx oscillation, check static path, optionally replan or abort."""
    cmd = tick.cmd
    progress = tick.progress
    if abs(cmd.vx) > 0.05:
        sign = 1 if cmd.vx > 0 else -1
        ep.vx_sign_history.append((tick.now, sign))
        ep.vx_sign_history = [
            (t, s) for t, s in ep.vx_sign_history if tick.now - t <= 3.0
        ]
    oscillating = False
    if len(ep.vx_sign_history) >= 4:
        flips = sum(
            1
            for i in range(1, len(ep.vx_sign_history))
            if ep.vx_sign_history[i][1] != ep.vx_sign_history[i - 1][1]
        )
        oscillating = flips >= 3

    replan_due = tick.now - ep.last_replan >= nav._replan_period  # noqa: SLF001
    static_blocked = False
    live_blocked = False
    pose_jumped = ep.pending_loc_replan
    if ep.last_tick_pose is not None:
        pose_jumped = pose_jumped or (
            distance_m(tick.pose, ep.last_tick_pose) >= ep.pose_jump_replan_m
        )
    ep.last_tick_pose = tick.pose
    if replan_due or pose_jumped:
        with nav._global_cache_lock:  # noqa: SLF001
            cached_occ = nav._global_occ_cache  # noqa: SLF001
            cached_costs = nav._global_costs_cache  # noqa: SLF001
        if cached_occ is not None and cached_costs is not None:
            static_blocked = path_blocked_on_costmap(
                cached_occ,
                cached_costs,
                tick.path,
                robot_radius_m=nav._robot_radius,  # noqa: SLF001
                from_pose=tick.pose,
                ahead_m=ep.path_block_horizon_m,
            )
            if replan_due and not static_blocked:
                live_blocked = _live_route_replan_due(
                    nav, ep, tick, cached_occ, cached_costs
                )
        else:
            map_data = nav._world.get_map()  # noqa: SLF001
            masks = nav._zone_masks(map_data)  # noqa: SLF001
            keepout = None if masks is None else masks.keepout
            static_blocked = map_data is not None and path_blocked(
                map_data,
                tick.path,
                inflation_radius_m=nav._inflation,  # noqa: SLF001
                robot_radius_m=nav._robot_radius,  # noqa: SLF001
                from_pose=tick.pose,
                ahead_m=ep.path_block_horizon_m,
                keepout_mask=keepout,
            )
        if pose_jumped and not static_blocked:
            ep.pending_loc_replan = False

    backup_exhausted = (
        ep.backup_attempts >= nav._backup_max_attempts and tick.local_blocked  # noqa: SLF001
    )
    osc_replan = bool(oscillating and tick.local_blocked and not tick.nose_clear)
    spin_rock = bool(
        progress.get("spin_blocked") and oscillating and not tick.nose_clear
    )
    should_replan = (replan_due or pose_jumped) and (
        static_blocked or live_blocked or osc_replan or spin_rock or backup_exhausted
    )
    if replan_due and not should_replan:
        ep.last_replan = tick.now
    if should_replan and nav._defer_periodic_replan(  # noqa: SLF001
        static_blocked=static_blocked,
        nose_clear=tick.nose_clear,
        corridor_open=tick.corridor_yaw is not None,
        pose_jumped=pose_jumped,
        osc_replan=osc_replan,
        spin_rock=spin_rock,
        backup_exhausted=backup_exhausted,
    ):
        ep.last_replan = tick.now
        nav._last_replan_trigger = (  # noqa: SLF001
            "deferred static_blocked; scan can continue"
        )
        return PeriodicReplanResult()
    if not should_replan:
        return PeriodicReplanResult()

    old_path = tick.path
    outcome = apply_periodic_replan(
        nav,
        ep,
        tick,
        static_blocked=static_blocked,
        pose_jumped=pose_jumped,
        oscillating=oscillating,
        live_blocked=live_blocked,
    )
    if live_blocked:
        ep.last_live_route_replan_at = tick.now
        if tick.path is old_path:
            ep.live_route_replan_fails += 1
        else:
            ep.live_route_blocked_since = None
            ep.live_route_replan_fails = 0
    if outcome.abort_msg == "static_replan_fail":
        clearance = progress.get("forward_clearance_m")
        has_room = clearance is None or float(clearance) >= 0.35
        obstacle = str(progress.get("obstacle") or "")
        lidar_open = obstacle not in ("stop", "hold", "no_scan") and has_room
        if ep.failed_static_replan >= ep.static_replan_fail_limit and not lidar_open:
            nav._world.stop()  # noqa: SLF001
            nav._set_status(  # noqa: SLF001
                state="failed",
                active=False,
                error_msg="replan failed (path blocked)",
            )
            return PeriodicReplanResult(abort=True)
    return PeriodicReplanResult()
