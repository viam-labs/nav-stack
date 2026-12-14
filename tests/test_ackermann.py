"""Ackermann (car-like, no turn in place) support."""

from __future__ import annotations

import asyncio
import math
import random
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.config import ACKERMANN, NavConfig
from src.nav.control import maneuver as mv
from src.nav.control.controller import (
    FollowerConfig,
    _ackermann_goal_command,
    pursuit_command,
)
from src.nav.control.escape import EscapeMachine
from src.nav.control.footprint_guard import FootprintGuard, GuardConfig, _rect_dist
from src.nav.control.supervisor import NavSupervisor
from src.nav.io.viam_io import ViamWorldIO
from src.nav.motion import base_envelope as env
from src.nav.motion.simple_motion import (
    DriveCommand,
    compute_drive_command,
    config_from_nav,
)
from src.nav.types import Pose2D

ACK = {"kinematics": "ackermann", "min_turning_radius_m": 0.8}


def _nav(**extra):
    return NavConfig.from_dict({"slam_service": "slam", "base": "b", **extra})


def test_ackermann_config_keeps_radius():
    cfg = _nav(**ACK)
    assert cfg.kinematics == ACKERMANN
    assert cfg.min_turning_radius_m == 0.8


@pytest.mark.parametrize("radius", [None, 0, -1.0])
def test_ackermann_without_radius_is_rejected(radius):
    with pytest.raises(ValueError, match="min_turning_radius_m"):
        _nav(kinematics="ackermann", min_turning_radius_m=radius)


def test_radius_is_ignored_for_differential():
    assert _nav(min_turning_radius_m=0.8).min_turning_radius_m is None


R = 0.8


def test_limit_to_turn_radius_never_spins_or_strafes():
    rng = random.Random(0)
    for _ in range(5000):
        vx, vy, vt = rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2), rng.uniform(-2, 2)
        for fn in (env.limit_to_turn_radius, env.sanitize_base_cmd):
            ox, oy, ot = fn(vx, vy, vt, min_turn_radius_m=R)
            assert oy == 0.0
            assert ox != 0.0 or ot == 0.0
            assert abs(ot) <= abs(ox) / R + 1e-9


def test_slow_arc_keeps_its_curvature():
    # 0.06 m/s on R=0.8 is 0.075 rad/s: under the diff-drive yaw deadband,
    # which would have driven this arc straight.
    vx, _, vt = env.sanitize_base_cmd(0.06, 0.0, 0.075, min_turn_radius_m=R)
    assert vx == 0.06 and abs(vt - 0.075) < 1e-12


def test_reverse_arc_keeps_its_sign():
    vx, _, vt = env.sanitize_base_cmd(-0.2, 0.0, -0.9, min_turn_radius_m=R)
    assert vx == -0.2 and abs(vt + 0.25) < 1e-12


def test_limit_to_turn_radius_is_identity_without_radius():
    assert env.limit_to_turn_radius(0.01, 0.3, 2.0, min_turn_radius_m=None) == (
        0.01,
        0.3,
        2.0,
    )


def test_keep_arc_inside_envelope_clamps_by_radius():
    assert env.keep_arc_inside_envelope(0.1, 1.0, min_turn_radius_m=R) == (0.1, 0.125)
    assert env.keep_arc_inside_envelope(-0.1, 1.0, min_turn_radius_m=R) == (
        -0.1,
        0.125,
    )


def test_lift_sub_deadband_never_spins_with_radius():
    blocked_arc = DriveCommand(0.13, 0.0, 0.0325, False)
    out = env.lift_sub_deadband(
        blocked_arc, forward_clearance_m=0.36, body_length_m=0.72, min_turn_radius_m=R
    )
    assert out == blocked_arc  # yaw survives the sanitizer; no spin substitute
    tiny_yaw = env.lift_sub_deadband(
        DriveCommand(0.0, 0.0, 0.03, False), min_turn_radius_m=R
    )
    assert tiny_yaw == DriveCommand(0.0, 0.0, 0.0, False)
    tiny_rev = env.lift_sub_deadband(
        DriveCommand(-0.03, 0.0, 0.0, False), min_turn_radius_m=R
    )
    assert tiny_rev.vx <= -0.10 and tiny_rev.vtheta == 0.0


@pytest.mark.asyncio
async def test_viam_world_io_never_sends_a_spin_with_radius():
    loop = asyncio.get_event_loop()
    base = MagicMock()
    base.name = "car"
    base.set_velocity = AsyncMock()
    slam = MagicMock(spec=["get_position", "do_command"])
    slam.get_position = AsyncMock(
        return_value=SimpleNamespace(
            x=0.0, y=0.0, z=0.0, o_x=0.0, o_y=0.0, o_z=1.0, theta=0.0
        )
    )
    world = ViamWorldIO(
        slam=slam,
        base=base,
        loop=loop,
        cameras={},
        lidars=[],
        base_velocity_convention="viam",
        min_turn_radius_m=R,
    )
    await asyncio.to_thread(world.set_velocity, 0.0, 0.0, 0.6)
    angular = base.set_velocity.await_args.kwargs["angular"]
    assert angular.z == 0.0


def test_ackermann_requires_the_footprint_guard():
    with pytest.raises(ValueError, match="footprint guard"):
        NavSupervisor(MagicMock(), _nav(**ACK), footprint_guard=False)


def test_supervisor_passes_radius_to_guard_and_follower():
    sup = NavSupervisor(
        MagicMock(),
        _nav(**ACK, footprint_length_m=0.72, footprint_width_m=0.59),
        nav_loc_refine_on_disagree=False,
    )
    assert sup._guard.cfg.min_turn_radius_m == R
    assert sup._follower.ackermann is True
    assert sup._follower.min_turn_radius_m == R
    # Body-center pivot: padding grows by d²/2R with d = length / 4.
    plain = NavSupervisor(
        MagicMock(),
        _nav(footprint_length_m=0.72, footprint_width_m=0.59),
        nav_loc_refine_on_disagree=False,
    )
    d = 0.72 / 4.0
    assert (
        abs(sup._guard.cfg.padding_m - plain._guard.cfg.padding_m - d * d / (2 * R))
        < 1e-9
    )


HL, HW = 0.36, 0.295
START = Pose2D(0.0, 0.0, 0.0)


def _car_guard():
    return FootprintGuard(
        GuardConfig(
            length_m=2 * HL, width_m=2 * HW, padding_m=0.04, min_turn_radius_m=R
        )
    )


def _line(x0, y0, x1, y1):
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.03))
    return [
        [x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)] for i in range(n)
    ]


def _corridor(width, x0=-3.0, x1=3.0):
    h = width / 2
    return np.array(_line(x0, h, x1, h) + _line(x0, -h, x1, -h))


def _replay(plan, pose=START):
    """End pose of following ``plan`` exactly."""
    x, y, th = pose.x, pose.y, pose.theta
    for seg in plan:
        assert seg.kind not in (mv.LEFT, mv.RIGHT), "turned in place"
        if seg.kind in (mv.FORWARD, mv.BACK):
            s = seg.amount if seg.kind == mv.FORWARD else -seg.amount
            x, y = x + s * math.cos(th), y + s * math.sin(th)
            continue
        steps = round(seg.amount / mv.STEP_RAD)
        d, st = mv.ARCS[seg.kind]
        for _ in range(steps):
            x, y, th = mv.arc_end(x, y, th, d, st, R)
    return Pose2D(x, y, th)


def test_hallway_turnaround_is_a_multi_point_turn():
    pts = _corridor(2.5 * R)
    plan = mv.plan_maneuver(_car_guard(), START, pts, Pose2D(-3.0, 0.0, 0.0))
    assert plan is not None and len(plan) >= 3
    end = _replay(plan)
    bearing = math.atan2(-end.y, -3.0 - end.x) - end.theta
    assert abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= mv.GOAL_TOL_RAD


def test_too_narrow_to_turn_has_no_plan():
    assert (
        mv.plan_maneuver(_car_guard(), START, _corridor(0.8), Pose2D(-3.0, 0.0, 0.0))
        is None
    )


@pytest.mark.parametrize(
    "goal", [Pose2D(0.6, 0.4, math.pi / 2), Pose2D(0.05, 0.0, math.pi / 4)]
)
def test_reach_pose_parks_within_tolerance(goal):
    g = _car_guard()
    plan = mv.plan_maneuver(g, START, np.zeros((0, 2)), None, goal_pose=goal)
    assert plan is not None
    end = _replay(plan)
    assert (
        math.hypot(end.x - goal.x, end.y - goal.y)
        <= max(g.cfg.goal_xy_tol_m, 2 * mv._CELL_M) + 1e-6
    )
    yaw = math.atan2(math.sin(end.theta - goal.theta), math.cos(end.theta - goal.theta))
    assert abs(yaw) <= max(g.cfg.goal_yaw_tol_rad, 0.6 * mv.STEP_RAD) + 1e-6


def test_car_search_is_fast_enough_for_the_control_loop():
    # Worst case: closed all round, so the whole reachable space is searched.
    box = np.array(
        _line(-1.0, 0.6, 1.0, 0.6)
        + _line(-1.0, -0.6, 1.0, -0.6)
        + _line(1.0, -0.6, 1.0, 0.6)
        + _line(-1.0, -0.6, -1.0, 0.6)
    )
    g = _car_guard()
    mv.plan_maneuver(g, START, box, Pose2D(-3.0, 0.0, 0.0))  # warm numpy
    # The searches' own CPU time, so other test workers do not count. They
    # take 0.36 s on an Apple M-series Mac and 1.4-2.0 s on CI's amd64
    # runners (2026-12-14), so the budget allows twice the slowest of those.
    t = time.thread_time()
    mv.plan_maneuver(g, START, box, Pose2D(-3.0, 0.0, 0.0))
    mv.plan_maneuver(g, START, _corridor(2.5 * R), Pose2D(-3.0, 0.0, 0.0))
    # ponytail: the Option B tripwire. Over budget -> Hybrid-A*, not tuning.
    assert time.thread_time() - t < 4.0


def _drive(g, pose, cmd_fn, ticks=2000, dt=0.05, pts=np.zeros((0, 2))):
    """Ideal car kinematics under the sanitizer; returns final pose, closest."""
    closest = math.inf
    for _ in range(ticks):
        out = cmd_fn(pose)
        if out is None:
            break
        # The runner's commands are (vx, vy, vtheta); a car never slides.
        vx, _, w = env.sanitize_base_cmd(out[0], out[1], out[2], min_turn_radius_m=R)
        th = pose.theta + w * dt
        pose = Pose2D(
            pose.x + vx * math.cos(th) * dt, pose.y + vx * math.sin(th) * dt, th
        )
        if len(pts):
            here = np.array([[pose.x, pose.y, pose.theta]])
            closest = min(closest, float(_rect_dist(here, pts, HL, HW).min()))
    return pose, closest


def test_runner_drives_a_parking_plan():
    g = _car_guard()
    goal = Pose2D(0.6, 0.4, math.pi / 2)
    first = g.maneuver.start(g, START, np.zeros((0, 2)), None, goal_pose=goal)
    assert first is not None
    end, _ = _drive(g, START, lambda p: g.maneuver.step(g, p, np.zeros((0, 2))))
    assert math.hypot(end.x - goal.x, end.y - goal.y) < 0.15
    yaw = math.atan2(math.sin(end.theta - goal.theta), math.cos(end.theta - goal.theta))
    assert abs(yaw) < math.radians(15)


def test_runner_turns_around_in_a_hallway_without_touching():
    g = _car_guard()
    pts = _corridor(2.5 * R)
    target = Pose2D(-3.0, 0.0, 0.0)
    assert g.maneuver.start(g, START, pts, target) is not None
    end, closest = _drive(g, START, lambda p: g.maneuver.step(g, p, pts), pts=pts)
    assert closest > 0.0
    bearing = math.atan2(target.y - end.y, target.x - end.x) - end.theta
    assert abs(math.atan2(math.sin(bearing), math.cos(bearing))) < math.radians(25)


def test_reach_pose_outside_search_radius_returns_none_fast():
    g = _car_guard()
    t0 = time.perf_counter()
    plan = mv.plan_maneuver(
        g, START, np.zeros((0, 2)), None, goal_pose=Pose2D(3.0, 0.0, 0.0)
    )
    assert plan is None
    assert time.perf_counter() - t0 < 0.05


def test_guard_turns_a_turn_request_into_a_maneuver():
    g = _car_guard()
    res = g.guard(
        START,
        0.0,
        0.6,
        _corridor(2.5 * R),
        target=Pose2D(-3.0, 0.0, 0.0),
        max_dist_m=3.0,
        plan=True,
    )
    assert res.state == "maneuver"
    assert res.vx != 0.0  # never a spin


def test_guard_parks_even_inside_xy_tolerance():
    g = _car_guard()
    res = g.guard(
        START,
        0.0,
        0.3,
        np.zeros((0, 2)),
        target=Pose2D(0.0, 0.0, 0.0),
        max_dist_m=0.0,
        plan=True,
        allow_steer=False,
        goal_pose=Pose2D(0.0, 0.0, math.pi / 4),
    )
    assert res.state == "maneuver" and res.vx != 0.0


def test_guard_never_offers_a_spin_or_a_tight_arc():
    g = _car_guard()
    wall = np.array(_line(HL + 0.06, -1.0, HL + 0.06, 1.0))  # nose to a wall
    res = g.guard(
        START, 0.2, 0.0, wall, target=Pose2D(3.0, 0.0, 0.0), max_dist_m=3.0, plan=True
    )
    assert not (res.vx == 0.0 and res.vtheta != 0.0)
    assert res.vx == 0.0 or abs(res.vtheta) <= abs(res.vx) / R + 1e-9


def _car_follower():
    return replace(FollowerConfig(), ackermann=True, min_turn_radius_m=R)


def test_pursuit_arcs_up_to_100_degrees_instead_of_spinning():
    cmd, rotating = pursuit_command(START, Pose2D(0.0, 1.0, 0.0), cfg=_car_follower())
    assert not rotating and cmd.vx > 0.0
    assert abs(cmd.vtheta) <= cmd.vx / R + 1e-9


def test_pursuit_past_100_degrees_asks_for_a_maneuver():
    cmd, rotating = pursuit_command(START, Pose2D(-1.0, 0.2, 0.0), cfg=_car_follower())
    assert rotating and cmd.vx == 0.0 and cmd.vtheta != 0.0  # intent for the guard


def test_parking_does_not_drop_back_to_pursuit_just_past_r():
    goal = Pose2D(0.9, 0.0, math.pi / 2)  # 0.9 m: past R, inside 1.5·R
    cmd, rotating, park = _ackermann_goal_command(
        START,
        goal,
        cfg=_car_follower(),
        rotate_active=True,
        prev_cmd=None,
        speed_mps=None,
    )
    assert park and rotating and cmd.vx == 0.0
    _cmd, _rot, park = _ackermann_goal_command(
        START,
        goal,
        cfg=_car_follower(),
        rotate_active=False,
        prev_cmd=None,
        speed_mps=None,
    )
    assert not park


def test_parking_holds_while_a_maneuver_runs_however_far():
    goal = Pose2D(2.0, 0.0, math.pi / 2)  # past 1.5·R
    kw = dict(cfg=_car_follower(), rotate_active=True, prev_cmd=None, speed_mps=None)
    cmd, _rot, park = _ackermann_goal_command(START, goal, maneuver_active=True, **kw)
    assert park and cmd.vx == 0.0
    _cmd, _rot, park = _ackermann_goal_command(START, goal, maneuver_active=False, **kw)
    assert not park


def test_escape_never_sees_room_to_spin_for_a_car():
    m = EscapeMachine()
    sense = SimpleNamespace(
        guard=_car_guard(), guard_pts=np.zeros((0, 2)), scan=object()
    )
    # Open floor: a diff-drive robot would be clear to spin here.
    assert m._spin_clear(sense) is False
    assert m._guard_spin_clear(sense, 1.0) is False


def test_simple_motion_finishes_at_the_point_without_final_heading():
    cfg = config_from_nav(max_vel_x=0.3, max_vel_theta=0.8, final_heading=False)
    cmd = compute_drive_command(
        START, Pose2D(0.0, 0.0, math.pi / 2), cfg=cfg, linear_mps=0.3
    )
    assert cmd.done
