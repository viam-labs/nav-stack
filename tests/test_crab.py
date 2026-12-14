"""Bases that move sideways: ``kinematics`` ``crab`` and ``omni``.

A ``crab`` base (four-wheel steering with Ackermann and crab modes, such as an
AgiBot G2) drives forward/back and turns, or drives forward/back and sideways,
but never slides while it turns. An ``omni`` base takes any mix. Nav uses the
sideways motion in two places: the last ``slide_max_m`` of a path is driven
sideways holding the heading, and the maneuver search may slide out of a spot
where a turn does not fit (``test_maneuver``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import CRAB, DIFFERENTIAL, OMNI, NavConfig
from src.geom.conversions import Pose2D
from src.nav.control.controller import (
    FollowerConfig,
    compute_path_command,
    limit_twist_rate,
    remaining_path_m,
    slide_command,
)
from src.nav.control.escape import bumper_wants_reverse, undrivable_nose
from src.nav.control.footprint_guard import (
    FootprintGuard,
    GuardConfig,
    _arc_poses,
    _twist_poses,
)
from src.nav.motion.base_envelope import (
    LIN_EPS_MPS,
    fit_kinematics,
    sanitize_base_cmd,
)
from src.nav.motion.simple_motion import DriveCommand, SimpleMotionConfig
from src.nav.types import Path2D

from . import test_tight_spaces as tts
from . import tight_space_sim as sim

HL, HW = 0.36, 0.295


def _nav(**extra) -> NavConfig:
    return NavConfig.from_dict({"slam_service": "slam", "base": "b", **extra})


def _follower(kinematics: str = CRAB, **extra) -> FollowerConfig:
    cfg = FollowerConfig(
        kinematics=kinematics,
        max_vel_y=0.15 if kinematics != DIFFERENTIAL else 0.0,
        slide_max_m=1.0,
        **extra,
    )
    cfg.motion = SimpleMotionConfig(
        xy_tolerance_m=0.05,
        yaw_tolerance_rad=math.radians(3.0),
        max_linear_mps=0.3,
        max_angular_rad_s=0.6,
    )
    return cfg


def _guard(**extra) -> FootprintGuard:
    return FootprintGuard(
        GuardConfig(
            length_m=2 * HL,
            width_m=2 * HW,
            padding_m=0.04,
            sideways=True,
            max_vel_y=0.15,
            **extra,
        )
    )


def _line(x0, y0, x1, y1):
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.03))
    return np.array(
        [[x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)] for i in range(n)]
    )


def _straight(x0, y0, x1, y1, goal_theta=0.0) -> Path2D:
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.05) + 1)
    pts = tuple(
        (x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)) for i in range(n)
    )
    return Path2D(points=pts, goal_theta=goal_theta)


# --- config ----------------------------------------------------------------


def test_crab_is_a_kinematics_and_slides_at_half_the_forward_speed_by_default():
    cfg = _nav(kinematics="crab", max_linear_velocity=0.3)
    assert cfg.kinematics == CRAB
    assert cfg.max_vel_y == pytest.approx(0.15)
    assert cfg.moves_sideways()
    assert cfg.slide_max_m == pytest.approx(1.0)


def test_sideways_settings_can_be_set_and_are_checked():
    cfg = _nav(kinematics="omni", max_vel_y=0.25, slide_max_m=0.5)
    assert (cfg.max_vel_y, cfg.slide_max_m) == (0.25, 0.5)
    with pytest.raises(ValueError, match="max_vel_y"):
        _nav(kinematics="crab", max_vel_y=-0.1)
    with pytest.raises(ValueError, match="slide_max_m"):
        _nav(kinematics="crab", slide_max_m=-1)


def test_a_differential_base_never_moves_sideways():
    assert not _nav().moves_sideways()
    assert not _nav(kinematics="differential", max_vel_y=0.3).moves_sideways()


# --- what reaches the base ---------------------------------------------------


@pytest.mark.parametrize(
    "kinematics,cmd,expected",
    [
        (DIFFERENTIAL, (0.2, 0.1, 0.3), (0.2, 0.0, 0.3)),
        (CRAB, (0.2, 0.1, 0.3), (0.2, 0.1, 0.0)),
        (CRAB, (0.2, 0.0, 0.3), (0.2, 0.0, 0.3)),
        (CRAB, (0.1, 0.1, 0.0), (0.1, 0.1, 0.0)),
        (OMNI, (0.2, 0.1, 0.3), (0.2, 0.1, 0.3)),
    ],
)
def test_commands_are_fitted_to_what_the_base_can_drive(kinematics, cmd, expected):
    out = fit_kinematics(DriveCommand(*cmd, False), kinematics)
    assert (out.vx, out.vy, out.vtheta) == pytest.approx(expected)


def test_forward_and_sideways_speed_pass_the_deadband_together():
    # A diagonal slide keeps its small forward part instead of turning sideways.
    assert sanitize_base_cmd(0.03, 0.1, 0.0) == pytest.approx((0.03, 0.1, 0.0))
    # Under the deadband together, both go.
    assert sanitize_base_cmd(0.03, 0.03, 0.0) == (0.0, 0.0, 0.0)
    # The differential spin rule still applies without a slide.
    assert sanitize_base_cmd(0.03, 0.0, 0.5) == pytest.approx((0.0, 0.0, 0.5))


def test_the_stiction_floor_keeps_a_diagonal_slide_on_its_line():
    from src.nav.motion.simple_motion import apply_velocity_floor

    cfg = SimpleMotionConfig(
        max_linear_mps=0.3, min_linear_mps=0.12, min_angular_rad_s=0.15
    )
    out = apply_velocity_floor(DriveCommand(0.03, 0.06, 0.0, False), cfg)
    assert math.hypot(out.vx, out.vy) == pytest.approx(0.12)
    assert out.vy / out.vx == pytest.approx(2.0)
    assert out.vtheta == 0.0


# --- the collision guard -------------------------------------------------------


def test_twist_poses_without_a_slide_are_the_arc_poses():
    start = Pose2D(0.3, -0.2, 0.7)
    for v, w in ((0.3, 0.0), (0.3, 0.4), (-0.2, 0.5)):
        assert _twist_poses(start, v, 0.0, w, 0.6, 0.025) == pytest.approx(
            _arc_poses(start, v, w, 0.6, 0.025)
        )


def test_twist_poses_slide_left_of_the_heading():
    start = Pose2D(0.0, 0.0, math.pi / 2)  # facing +y: its left is -x
    poses = _twist_poses(start, 0.0, 0.2, 0.0, 0.5, 0.05)
    assert poses[-1] == pytest.approx([-0.5, 0.0, math.pi / 2])


def test_guard_stops_a_slide_into_a_wall_and_allows_one_away():
    g = _guard()
    wall = _line(-1.0, HW + 0.10, 1.0, HW + 0.10)
    into = g.guard(Pose2D(0.0, 0.0, 0.0), 0.0, 0.0, wall, vy=0.15)
    assert into.state == "blocked" and (into.vx, into.vy) == (0.0, 0.0)
    away = g.guard(Pose2D(0.0, 0.0, 0.0), 0.0, 0.0, wall, vy=-0.15)
    assert away.state == "clear" and away.vy == pytest.approx(-0.15)


def test_guard_slows_a_slide_toward_something_further_off():
    g = _guard()
    # 16 cm of free travel past the padding: time to collision allows 0.1 m/s.
    wall = _line(-1.0, HW + 0.20, 1.0, HW + 0.20)
    res = g.guard(Pose2D(0.0, 0.0, 0.0), 0.0, 0.0, wall, vy=0.15)
    assert res.state == "slow"
    assert res.vy == pytest.approx(0.1, abs=0.01) and res.vx == 0.0


def test_guard_regulates_a_diagonal_slide_along_its_own_line():
    g = _guard()
    # A post ahead and to the left: on the diagonal's line, not straight ahead.
    post = np.array([[HL + 0.25, HW + 0.25]])
    straight = g.guard(Pose2D(0.0, 0.0, 0.0), 0.15, 0.0, post)
    assert straight.state == "clear"
    diagonal = g.guard(Pose2D(0.0, 0.0, 0.0), 0.15, 0.0, post, vy=0.15)
    assert diagonal.state in ("slow", "blocked")
    assert math.hypot(diagonal.vx, diagonal.vy) < math.hypot(0.15, 0.15)


# --- the follower ------------------------------------------------------------


def test_rate_limit_on_a_crab_base_stops_the_turn_when_the_slide_starts():
    cfg = _follower(CRAB)
    turning = DriveCommand(0.0, 0.0, 0.5, False)
    out = limit_twist_rate(
        DriveCommand(0.0, 0.15, 0.0, False), turning, cfg=cfg, dt_s=0.1
    )
    assert out.vtheta == 0.0
    # Ramped from rest, but at least to a speed the base keeps.
    assert LIN_EPS_MPS <= out.vy < 0.15


def test_rate_limit_stops_a_slide_at_once():
    cfg = _follower(CRAB)
    sliding = DriveCommand(0.0, 0.15, 0.0, False)
    out = limit_twist_rate(
        DriveCommand(0.0, 0.0, 0.4, False), sliding, cfg=cfg, dt_s=0.1
    )
    assert out.vy == 0.0 and out.vtheta > 0.0


def test_rate_limit_on_a_differential_base_never_slides():
    cfg = _follower(DIFFERENTIAL)
    out = limit_twist_rate(DriveCommand(0.2, 0.15, 0.0, False), None, cfg=cfg, dt_s=0.1)
    assert out.vy == 0.0


def test_slide_command_goes_sideways_without_turning():
    cfg = _follower(CRAB)
    path = _straight(0.0, 0.0, 0.0, 0.6)  # straight to the robot's left
    cmd = slide_command(Pose2D(0.0, 0.0, 0.0), path, cfg=cfg)
    assert cmd.vtheta == 0.0 and abs(cmd.vx) < 1e-6
    assert cmd.vy == pytest.approx(0.15)  # held to max_vel_y


def test_slide_command_turns_to_the_goal_heading_once_there():
    cfg = _follower(CRAB)
    path = _straight(0.0, 0.0, 0.0, 0.6, goal_theta=math.radians(40.0))
    at_goal = Pose2D(0.0, 0.59, 0.0)
    cmd = slide_command(at_goal, path, cfg=cfg)
    assert (cmd.vx, cmd.vy) == (0.0, 0.0) and cmd.vtheta > 0.0
    # Still turning, a few cm of drift inside the tolerance does not start a
    # slide back (which would swing the wheels twice).
    drifted = Pose2D(0.0, 0.555, math.radians(10.0))
    again = slide_command(drifted, path, cfg=cfg, prev_cmd=cmd)
    assert (again.vx, again.vy) == (0.0, 0.0) and again.vtheta > 0.0
    assert slide_command(Pose2D(0.0, 0.6, math.radians(40.0)), path, cfg=cfg).done


def test_an_omni_base_turns_toward_the_goal_heading_while_it_slides():
    cfg = _follower(OMNI)
    path = _straight(0.0, 0.0, 0.0, 0.6, goal_theta=math.radians(40.0))
    cmd = slide_command(Pose2D(0.0, 0.0, 0.0), path, cfg=cfg)
    assert cmd.vy > 0.0 and cmd.vtheta > 0.0


def test_the_end_of_a_path_is_slid_only_by_a_base_that_slides():
    path = _straight(0.0, 0.0, 0.0, 0.6)
    start = Pose2D(0.0, 0.0, 0.0)
    for kinematics, slides in ((CRAB, True), (OMNI, True), (DIFFERENTIAL, False)):
        cmd, progress = compute_path_command(
            start, path, cfg=_follower(kinematics), guard=_guard(), scan=None
        )
        assert bool(progress.get("slide")) == slides, kinematics
        assert (abs(cmd.vy) > 0.0) == slides, kinematics


def test_a_long_path_is_followed_as_before_until_its_last_metre():
    cfg = _follower(CRAB)
    path = _straight(0.0, 0.0, 3.0, 0.0)
    far = Pose2D(0.0, 0.0, 0.0)
    assert remaining_path_m(far, path) == pytest.approx(3.0)
    cmd, progress = compute_path_command(far, path, cfg=cfg, guard=_guard())
    assert not progress.get("slide") and cmd.vy == 0.0
    near = Pose2D(2.2, 0.0, 0.0)
    _cmd, progress = compute_path_command(near, path, cfg=cfg, guard=_guard())
    assert progress.get("slide")


def test_a_slide_with_no_room_is_driven_as_a_differential_base_would():
    cfg = _follower(CRAB)
    path = _straight(0.0, 0.0, 0.0, 0.6)
    beside = _line(-1.0, HW + 0.05, 1.0, HW + 0.05)
    cmd, progress = compute_path_command(
        Pose2D(0.0, 0.0, 0.0), path, cfg=cfg, guard=_guard(), guard_extra_pts=beside
    )
    # No slide into the wall. Turning toward the goal does not fit either,
    # so the maneuver search steps away from the wall first.
    assert not progress.get("slide")
    assert progress["obstacle"] == "maneuver" and cmd.vy < 0.0


# --- recoveries do not mistake a slide for standing still ---------------------


def test_recoveries_see_a_slide_as_motion():
    assert not bumper_wants_reverse(
        nose_clear=False,
        spin_blocked=True,
        cmd_vx=0.0,
        cmd_vtheta=0.0,
        cmd_vy=0.15,
        rear_open=True,
    )
    assert (
        undrivable_nose(
            nose_clear=False,
            waiting=False,
            vx=0.0,
            vy=0.15,
            vtheta=0.0,
            rear_open=True,
            spin_clear=True,
            bearing_rad=1.0,
        )
        is None
    )


# --- the whole of nav, in the tight-space simulator ---------------------------


def _run_sim(monkeypatch, kinematics, goal, *, start=None, extra=(), **overrides):
    start = start or Pose2D(3.0, 3.0, 0.0)
    return sim.run(
        sim.blank(6.0, 6.0),
        start,
        goal,
        monkeypatch=monkeypatch,
        extra_obstacles=extra,
        max_sim_s=60.0,
        nav_overrides={
            "kinematics": kinematics,
            "builtin": {"xy_goal_tolerance": 0.05, "yaw_goal_tolerance": 0.05},
            **overrides,
        },
    )


def test_a_crab_base_slides_to_a_goal_beside_it_without_turning(monkeypatch):
    r = _run_sim(monkeypatch, "crab", Pose2D(3.0, 3.6, 0.0))
    assert r.state == "succeeded", r.detail()
    assert r.contacts == 0
    headings = [abs(th) for _t, th, _vy in r.slide_trace]
    assert max(headings) < math.radians(2.0)
    assert any(vy > 0.1 for _t, _th, vy in r.slide_trace)
    # Never faster sideways than half the forward speed cap (0.4 m/s).
    assert max(abs(vy) for *_, vy in r.slide_trace) <= 0.2 + 1e-9


def test_a_differential_base_never_slides(monkeypatch):
    r = _run_sim(monkeypatch, "differential", Pose2D(3.0, 3.6, 0.0))
    assert r.state == "succeeded", r.detail()
    assert all(vy == 0.0 for *_, vy in r.slide_trace)


def test_a_crab_base_never_turns_while_it_slides(monkeypatch):
    r = _run_sim(monkeypatch, "crab", Pose2D(2.7, 3.5, math.radians(30.0)))
    assert r.state == "succeeded", r.detail()
    assert r.contacts == 0
    for (t, _x, _y, _vx, w), (t2, _th, vy) in zip(r.trace, r.slide_trace):
        assert t == t2
        assert not (vy != 0.0 and w != 0.0)


def test_a_crab_base_slides_past_a_box_without_touching_it(monkeypatch):
    # A box just ahead of the robot's left front corner; the goal is beside it.
    box = (3.45, 3.25, 3.75, 3.55)
    r = _run_sim(monkeypatch, "crab", Pose2D(3.0, 3.9, 0.0), extra=[box])
    assert r.state == "succeeded", r.detail()
    assert r.contacts == 0


# The tight-space scenarios (``test_tight_spaces``) as a crab base: the same
# routes fit or do not, and the body never touches anything. Two of the four
# sensing conditions keep the run short.
@pytest.mark.parametrize("cond", ["ideal", "noisy1"])
@pytest.mark.parametrize("name", list(tts.SCENARIOS))
def test_tight_spaces_as_a_crab_base(monkeypatch, name, cond):
    grid, start, goal, extras, fits = tts.SCENARIOS[name]()
    c = tts.CONDITIONS[cond]
    if fits and tts.NARROWEST[name] < sim.WIDTH + 2.0 * c["clearance_m"]:
        fits = False
    r = sim.run(
        grid,
        start,
        goal,
        extra_obstacles=extras,
        monkeypatch=monkeypatch,
        max_sim_s=90.0,
        noise=c["noise"],
        seed=c["seed"],
        clearance_m=c["clearance_m"],
        nav_overrides={"kinematics": "crab"},
    )
    d = tts._detail(r)
    assert r.contacts == 0, "body contact: " + d
    assert r.state == ("succeeded" if fits else "failed"), d
    assert r.length_flips() == 0, d


@pytest.mark.parametrize(
    "bearing,noise,seed",
    [(94, False, 0), (150, False, 0), (-120, False, 0), (94, True, 1)],
)
def test_a_crab_base_gets_out_from_beside_furniture_by_sliding(
    monkeypatch, bearing, noise, seed
):
    # A differential base takes 40-58 s here, backing up 3-10 s of it; a crab
    # base took 18-30 s and slid instead.
    grid, start, extras = tts._boxed_in()
    b = math.radians(bearing)
    goal = Pose2D(start.x + 3.0 * math.cos(b), start.y + 3.0 * math.sin(b), 0.0)
    r = sim.run(
        grid,
        start,
        goal,
        extra_obstacles=extras,
        monkeypatch=monkeypatch,
        max_sim_s=120.0,
        noise=noise,
        seed=seed,
        nav_overrides={"kinematics": "crab"},
    )
    d = tts._detail(r)
    assert r.contacts == 0, "body contact: " + d
    assert r.state == "succeeded", d
    assert r.sim_s < 40.0, d
    assert any(vy != 0.0 for *_, vy in r.slide_trace), d
