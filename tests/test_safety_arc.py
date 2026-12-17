"""Motion outside the safety sensor's arc is held to a low speed.

A certified personnel-detection sensor (an ultrasonic one covering about 160
degrees ahead, on the robot this was written for) protects motion into its
arc. Anything moving another way, the robot reversing or sliding sideways, a
corner or an outstretched arm swinging through a turn, may go no faster than
``safety_arc_outside_max_velocity`` (0.3 m/s).
"""

from __future__ import annotations

import asyncio
import math
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import NavConfig
from src.nav.control.supervisor import NavSupervisor
from src.nav.control.tick_output import finish_tick_output
from src.nav.io.viam_io import ViamWorldIO
from src.nav.motion.safety_arc import (
    SafetyArc,
    body_rects,
    fastest_uncovered_speed,
    limit_twist,
    turn_in_place_max_rad_s,
)
from src.nav.motion.simple_motion import DriveCommand

ARC = SafetyArc(width_deg=160.0)
# A 0.6 m long, 0.5 m wide base: corners 0.39 m from its center.
BASE = body_rects(0.30, 0.25)
CORNER_M = math.hypot(0.30, 0.25)


def _nav_cfg(**attrs) -> NavConfig:
    return NavConfig.from_dict(
        {
            "slam_service": "slam",
            "base": "base",
            "footprint_length_m": 0.6,
            "footprint_width_m": 0.5,
            **attrs,
        }
    )


def _sampled_uncovered_speed(vx, vy, vtheta, arc, rects, per_side=4000):
    """The same answer the slow way: walk the outline, point by point."""
    top = 0.0
    for x0, x1, y0, y1 in rects:
        corners = [(x1, y1), (x0, y1), (x0, y0), (x1, y0)]
        for i in range(4):
            (ax, ay), (bx, by) = corners[i], corners[(i + 1) % 4]
            for k in range(per_side + 1):
                t = k / per_side
                px, py = ax + t * (bx - ax), ay + t * (by - ay)
                ux, uy = vx - vtheta * py, vy + vtheta * px
                if not arc.covers(ux, uy):
                    top = max(top, math.hypot(ux, uy))
    return top


# --- straight lines ----------------------------------------------------------


def test_driving_forward_is_not_limited():
    assert limit_twist(0.6, 0.0, 0.0, ARC, BASE) == (0.6, 0.0, 0.0)


def test_reversing_is_held_to_the_limit():
    assert limit_twist(-0.6, 0.0, 0.0, ARC, BASE) == pytest.approx((-0.3, 0.0, 0.0))


def test_a_slow_reverse_is_left_alone():
    assert limit_twist(-0.15, 0.0, 0.0, ARC, BASE) == (-0.15, 0.0, 0.0)


def test_sliding_sideways_is_outside_a_160_degree_arc():
    assert limit_twist(0.0, 0.5, 0.0, ARC, BASE) == pytest.approx((0.0, 0.3, 0.0))
    assert limit_twist(0.0, -0.5, 0.0, ARC, BASE) == pytest.approx((0.0, -0.3, 0.0))


def test_the_edge_of_the_arc_counts_as_covered():
    half_circle = SafetyArc(width_deg=180.0)
    assert limit_twist(0.0, 0.5, 0.0, half_circle, BASE) == (0.0, 0.5, 0.0)


def test_a_diagonal_inside_the_arc_keeps_its_speed():
    # 45 degrees left of straight ahead.
    assert limit_twist(0.4, 0.4, 0.0, ARC, BASE) == (0.4, 0.4, 0.0)


def test_an_arc_facing_backward_protects_reversing_instead():
    rear = SafetyArc(width_deg=160.0, center_deg=180.0)
    assert limit_twist(-0.6, 0.0, 0.0, rear, BASE) == (-0.6, 0.0, 0.0)
    assert limit_twist(0.6, 0.0, 0.0, rear, BASE) == pytest.approx((0.3, 0.0, 0.0))


def test_an_arc_turned_to_the_left_covers_a_slide_to_the_left():
    left = SafetyArc(width_deg=160.0, center_deg=45.0)
    assert limit_twist(0.0, 0.5, 0.0, left, BASE) == (0.0, 0.5, 0.0)
    assert limit_twist(0.0, -0.5, 0.0, left, BASE) == pytest.approx((0.0, -0.3, 0.0))


def test_no_arc_at_all_limits_every_direction():
    blind = SafetyArc(width_deg=0.0)
    assert limit_twist(0.6, 0.0, 0.0, blind, BASE) == pytest.approx((0.3, 0.0, 0.0))


def test_a_full_circle_limits_nothing():
    everywhere = SafetyArc(width_deg=360.0)
    assert limit_twist(-0.6, 0.4, 1.5, everywhere, BASE) == (-0.6, 0.4, 1.5)


def test_a_limit_of_zero_stops_motion_outside_the_arc():
    none = SafetyArc(width_deg=160.0, outside_max_mps=0.0)
    assert limit_twist(-0.6, 0.0, 0.0, none, BASE) == (0.0, 0.0, 0.0)
    assert limit_twist(0.6, 0.0, 0.0, none, BASE) == (0.6, 0.0, 0.0)


# --- turns ---------------------------------------------------------------------


def test_a_turn_in_place_is_held_by_the_corner_that_swings_fastest():
    _, _, w = limit_twist(0.0, 0.0, 1.5, ARC, BASE)
    assert w == pytest.approx(0.3 / CORNER_M)
    assert turn_in_place_max_rad_s(ARC, BASE) == pytest.approx(0.3 / CORNER_M)
    # Either way round.
    assert limit_twist(0.0, 0.0, -1.5, ARC, BASE)[2] == pytest.approx(-0.3 / CORNER_M)


def test_a_slow_turn_in_place_is_left_alone():
    assert limit_twist(0.0, 0.0, 0.5, ARC, BASE) == (0.0, 0.0, 0.5)


def test_an_arm_reaching_past_the_base_slows_the_turn_more():
    arm = SimpleNamespace(x_min=0.3, x_max=0.9, y_min=-0.1, y_max=0.1)
    body = SimpleNamespace(parts=lambda: (arm,))
    rects = body_rects(0.30, 0.25, body)
    _, _, w = limit_twist(0.0, 0.0, 1.5, ARC, rects)
    assert w == pytest.approx(0.3 / math.hypot(0.9, 0.1))
    assert w < 0.3 / CORNER_M


def test_a_body_that_cannot_be_read_still_limits_by_the_base():
    def broken():
        raise RuntimeError("frame system not read yet")

    rects = body_rects(0.30, 0.25, SimpleNamespace(parts=broken))
    assert rects == BASE


def test_a_gentle_forward_arc_is_not_limited():
    # Every point of the body still moves ahead.
    assert limit_twist(0.6, 0.0, 0.5, ARC, BASE) == (0.6, 0.0, 0.5)


def test_a_command_is_slowed_as_a_whole_so_the_path_is_the_same():
    vx, vy, w = limit_twist(-0.6, 0.0, 0.4, ARC, BASE)
    assert vx / w == pytest.approx(-0.6 / 0.4)
    assert vy == 0.0
    assert fastest_uncovered_speed(vx, vy, w, ARC, BASE) == pytest.approx(0.3)


def test_a_point_between_two_corners_counts():
    # A sensor covering 270 degrees leaves only "backward, give or take 45"
    # uncovered. Turning in place to the left, all four corners move in
    # covered directions, but the middle of the left side moves straight
    # back. The fastest uncovered points are where that side's direction of
    # motion crosses the arc's edge, 0.25 m ahead of and behind its middle.
    wide = SafetyArc(width_deg=270.0)
    w = 1.5
    corners = ((0.3, 0.25), (-0.3, 0.25), (-0.3, -0.25), (0.3, -0.25))
    assert all(wide.covers(-w * py, w * px) for px, py in corners)
    top = fastest_uncovered_speed(0.0, 0.0, w, wide, BASE)
    assert top == pytest.approx(w * math.hypot(0.25, 0.25))
    assert top == pytest.approx(
        _sampled_uncovered_speed(0.0, 0.0, w, wide, BASE), abs=2e-3
    )
    assert limit_twist(0.0, 0.0, w, wide, BASE)[2] == pytest.approx(
        0.3 / math.hypot(0.25, 0.25)
    )


def test_nothing_on_the_outline_is_missed_whatever_the_command():
    rng = random.Random(7)
    arm = (0.3, 0.8, 0.05, 0.3)
    for _ in range(300):
        arc = SafetyArc(
            width_deg=rng.choice((0.0, 90.0, 160.0, 180.0, 270.0)),
            center_deg=rng.choice((0.0, 0.0, 30.0, -120.0, 180.0)),
        )
        rects = BASE + ([arm] if rng.random() < 0.5 else [])
        vx, vy = rng.uniform(-1.0, 1.0), rng.choice((0.0, rng.uniform(-0.5, 0.5)))
        w = rng.choice((0.0, rng.uniform(-2.0, 2.0)))
        exact = fastest_uncovered_speed(vx, vy, w, arc, rects)
        sampled = _sampled_uncovered_speed(vx, vy, w, arc, rects, per_side=400)
        # The walk can only fall short of the exact peak, by under a step.
        assert sampled <= exact + 1e-9
        assert exact - sampled <= abs(w) * 1.5e-3 + 1e-9
        lx, ly, lw = limit_twist(vx, vy, w, arc, rects)
        assert _sampled_uncovered_speed(lx, ly, lw, arc, rects, per_side=400) <= (
            0.3 + 1e-9
        )
        # Slowed, never sped up or redirected.
        assert abs(lx) <= abs(vx) and abs(ly) <= abs(vy) and abs(lw) <= abs(w)
        assert lx * vy == pytest.approx(ly * vx) and lx * w == pytest.approx(lw * vx)


# --- config ------------------------------------------------------------------


def test_without_the_setting_there_is_no_limit():
    cfg = _nav_cfg()
    assert cfg.safety_arc_deg is None
    assert cfg.safety_arc() is None


def test_the_arc_is_read_from_config_with_a_0_3_m_s_default():
    arc = _nav_cfg(safety_arc_deg=160).safety_arc()
    assert arc == SafetyArc(width_deg=160.0, center_deg=0.0, outside_max_mps=0.3)
    arc = _nav_cfg(
        safety_arc_deg=120,
        safety_arc_center_deg=-30,
        safety_arc_outside_max_velocity=0.2,
    ).safety_arc()
    assert arc == SafetyArc(width_deg=120.0, center_deg=-30.0, outside_max_mps=0.2)


def test_an_arc_of_zero_is_a_limit_not_off():
    arc = _nav_cfg(safety_arc_deg=0).safety_arc()
    assert arc is not None and arc.width_deg == 0.0


@pytest.mark.parametrize(
    "attrs",
    [
        {"safety_arc_deg": -1},
        {"safety_arc_deg": 400},
        {"safety_arc_deg": "wide"},
        {"safety_arc_deg": True},
        {"safety_arc_deg": float("nan")},
        {"safety_arc_deg": 160, "safety_arc_center_deg": 270},
        {"safety_arc_deg": 160, "safety_arc_outside_max_velocity": -0.1},
        {"safety_arc_deg": 160, "safety_arc_outside_max_velocity": "slow"},
    ],
)
def test_a_bad_setting_is_refused_not_ignored(attrs):
    with pytest.raises(ValueError, match="safety_arc"):
        _nav_cfg(**attrs)


# --- what reaches the base ---------------------------------------------------------


def _world(loop, limit=None, logs=None):
    base = MagicMock()
    base.set_velocity = AsyncMock()
    world = ViamWorldIO(
        slam=MagicMock(),
        base=base,
        loop=loop,
        logger=(logs.append if logs is not None else None),
    )
    world.safety_limit = limit
    return world, base


def _sent(base):
    """Each SetVelocity as (forward m/s, sideways-left m/s, turn rad/s)."""
    return [
        (
            round(c.kwargs["linear"].y / 1000.0, 4),
            round(-c.kwargs["linear"].x / 1000.0, 4),
            round(math.radians(c.kwargs["angular"].z), 4),
        )
        for c in base.set_velocity.await_args_list
    ]


def _arc_limit(vx, vy, vtheta):
    return limit_twist(vx, vy, vtheta, ARC, BASE)


@pytest.mark.asyncio
async def test_the_navigator_s_reverse_reaches_the_base_at_the_limit():
    world, base = _world(asyncio.get_running_loop(), _arc_limit)
    await asyncio.to_thread(world.set_velocity, -0.6, 0.0, 0.0)
    assert _sent(base) == [(-0.3, 0.0, 0.0)]
    assert world.last_drive()["safety_arc_limited"] is True


@pytest.mark.asyncio
async def test_forward_reaches_the_base_untouched():
    world, base = _world(asyncio.get_running_loop(), _arc_limit)
    await asyncio.to_thread(world.set_velocity, 0.6, 0.0, 0.0)
    assert _sent(base) == [(0.6, 0.0, 0.0)]
    assert "safety_arc_limited" not in world.last_drive()


@pytest.mark.asyncio
async def test_a_world_without_the_limit_sends_what_it_is_given():
    world, base = _world(asyncio.get_running_loop())
    await asyncio.to_thread(world.set_velocity, -0.6, 0.0, 0.0)
    assert _sent(base) == [(-0.6, 0.0, 0.0)]


@pytest.mark.asyncio
async def test_a_slowed_arc_the_base_would_drive_as_a_spin_is_limited_as_a_spin():
    # Slowed, this tight arc's forward speed falls under what the base drives
    # with that much turn, so it is sent as a turn in place: one that the
    # limit must hold too.
    world, base = _world(asyncio.get_running_loop(), _arc_limit)
    await asyncio.to_thread(world.set_velocity, 0.15, 0.0, 1.5)
    ((vx, vy, w),) = _sent(base)
    assert (vx, vy) == (0.0, 0.0)
    assert w == pytest.approx(0.3 / CORNER_M, abs=1e-3)


@pytest.mark.asyncio
async def test_a_limit_that_fails_stops_the_base_and_says_so_once():
    def broken(vx, vy, vtheta):
        raise RuntimeError("no footprint")

    logs: list = []
    world, base = _world(asyncio.get_running_loop(), broken, logs)
    await asyncio.to_thread(world.set_velocity, 0.6, 0.0, 0.0)
    await asyncio.to_thread(world.set_velocity, 0.5, 0.0, 0.0)
    assert all(s == (0.0, 0.0, 0.0) for s in _sent(base))
    assert sum("safety arc limit failed" in m for m in logs) == 1


@pytest.mark.asyncio
async def test_a_stop_never_waits_on_the_limit():
    def broken(vx, vy, vtheta):
        raise AssertionError("a stop must not ask")

    world, base = _world(asyncio.get_running_loop(), broken)
    await asyncio.to_thread(world.stop)
    assert _sent(base) == [(0.0, 0.0, 0.0)]


# --- the navigation service ----------------------------------------------------


def _service(**attrs):
    pytest.importorskip("viam")
    from src.models.navigation import NavigationService

    nav = NavigationService("nav")
    nav._cfg = _nav_cfg(**attrs)
    nav._base = MagicMock()
    nav._base.set_velocity = AsyncMock()
    manager = SimpleNamespace(
        node=None,
        cancel=lambda: None,
        get_pose_in_map=lambda: None,
        get_base_scan=lambda max_age_s: None,
    )
    runtime = SimpleNamespace(
        manager=manager,
        slam_cfg=SimpleNamespace(base_velocity_convention="viam"),
        localization_check={},
    )
    nav._resolve_runtime = MagicMock(return_value=runtime)
    return nav


def test_the_service_limits_by_its_config_and_body():
    nav = _service(safety_arc_deg=160)
    assert nav._limit_to_safety_arc(-0.6, 0.0, 0.0) == pytest.approx((-0.3, 0.0, 0.0))
    assert nav._limit_to_safety_arc(0.0, 0.0, 1.5)[2] == pytest.approx(0.3 / CORNER_M)
    arm = SimpleNamespace(x_min=0.3, x_max=0.9, y_min=-0.1, y_max=0.1)
    nav._robot_body = SimpleNamespace(parts=lambda: (arm,))
    assert nav._limit_to_safety_arc(0.0, 0.0, 1.5)[2] == pytest.approx(
        0.3 / math.hypot(0.9, 0.1)
    )


def test_the_service_without_the_setting_limits_nothing():
    nav = _service()
    assert nav._limit_to_safety_arc(-0.6, 0.3, 1.5) == (-0.6, 0.3, 1.5)


@pytest.mark.asyncio
async def test_a_robot_without_the_setting_is_sent_exactly_what_it_was_before():
    # Every robot without ``safety_arc_deg``: the service's limit is wired in
    # but must change nothing, whatever the command (fast reverse, slide,
    # spin, an arc the sanitizer rewrites, a sub-deadband crawl).
    loop = asyncio.get_running_loop()
    wired, wired_base = _world(loop, _service()._limit_to_safety_arc)
    plain, plain_base = _world(loop)
    commands = [
        (0.6, 0.0, 0.0),
        (-0.6, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, -0.5, 0.0),
        (0.0, 0.0, 1.5),
        (0.0, 0.0, -1.5),
        (0.15, 0.0, 1.5),
        (0.087, 0.0, 0.49),
        (-0.4, 0.3, 0.0),
        (0.5, 0.0, 0.9),
        (0.03, 0.0, 0.02),
        (0.0, 0.0, 0.0),
    ]
    for cmd in commands:
        await asyncio.to_thread(wired.set_velocity, *cmd)
        await asyncio.to_thread(plain.set_velocity, *cmd)
        assert "safety_arc_limited" not in wired.last_drive()
    assert _sent(wired_base) == _sent(plain_base)
    assert len(_sent(plain_base)) >= 10


@pytest.mark.asyncio
async def test_a_simple_go_to_s_reverse_reaches_the_base_at_the_limit(monkeypatch):
    from src.models import nav_core

    async def drive(*, set_velocity, **_kwargs):
        await set_velocity(-0.6, 0.0, 0.0)

    monkeypatch.setattr(nav_core, "drive_to_pose", drive)
    nav = _service(safety_arc_deg=160)
    await nav._simple_go_to(1.0, 0.0, 0.0)
    assert _sent(nav._base) == [(-0.3, 0.0, 0.0)]


@pytest.mark.asyncio
async def test_a_test_drive_is_limited_too():
    nav = _service(safety_arc_deg=160)
    out = await nav._test_drive({"vx": -0.6, "duration_s": 0.1})
    assert _sent(nav._base) == [(-0.3, 0.0, 0.0), (0.0, 0.0, 0.0)]
    assert out["sent"]["body_vx_mps"] == pytest.approx(-0.3)


# --- the navigator's tick ------------------------------------------------------


def test_the_tick_s_command_and_status_show_the_limit():
    world = SimpleNamespace(limit_to_safety_arc=_arc_limit)
    statuses: list = []
    nav = SimpleNamespace(
        _world=world,
        _apply_speed_zone=lambda pose, cmd: cmd,
        _lift_sub_deadband=lambda cmd, clearance: cmd,
        _note_phase_ms=lambda phase_ms: None,
        _set_status=lambda **kw: statuses.append(kw),
    )
    nav._apply_safety_arc = lambda cmd: NavSupervisor._apply_safety_arc(nav, cmd)
    tick = SimpleNamespace(
        pose=SimpleNamespace(x=0.0, y=0.0, theta=0.0),
        cmd=DriveCommand(-0.6, 0.0, 0.0, False),
        progress={},
        phase_ms={},
    )
    finish_tick_output(
        nav,
        tick,
        SimpleNamespace(traced=False),
        holding_for_localize=False,
        loc_hold=None,
        tick_started=0.0,
    )
    assert tick.cmd.vx == pytest.approx(-0.3)
    progress = statuses[-1]["progress"]
    assert progress["safety_arc_limited"] is True
    assert progress["cmd_vx_mps"] == pytest.approx(-0.3)


def test_a_tick_the_limit_leaves_alone_says_nothing():
    world = SimpleNamespace(limit_to_safety_arc=_arc_limit)
    nav = SimpleNamespace(_world=world)
    cmd = DriveCommand(0.5, 0.0, 0.2, False)
    assert NavSupervisor._apply_safety_arc(nav, cmd) is cmd
    # A world with no such limit (a test double, a simulator) is fine.
    assert NavSupervisor._apply_safety_arc(SimpleNamespace(_world=object()), cmd) is cmd
