"""Multi-point maneuvers for a turn the body cannot make where it stands."""

import math
import threading
import time
from dataclasses import dataclass

import numpy as np
import pytest

from src.nav.control import maneuver
from src.nav.control.footprint_guard import (
    FootprintGuard,
    GuardConfig,
    _arc_poses,
    _rect_dist,
    _rot_poses,
    _twist_poses,
)
from src.nav.control.maneuver import (
    BACK,
    FORWARD,
    LEFT,
    RIGHT,
    SLIDE_LEFT,
    SLIDE_RIGHT,
    ManeuverRunner,
    ManeuverSearch,
    describe,
    plan_maneuver,
)
from src.nav.types import Pose2D

HL, HW = 0.36, 0.295
START = Pose2D(0.0, 0.0, 0.0)


def _guard():
    return FootprintGuard(GuardConfig(length_m=2 * HL, width_m=2 * HW, padding_m=0.04))


def _sliding_guard():
    """A base that slides sideways (``crab`` / ``omni``) at up to 0.15 m/s."""
    return FootprintGuard(
        GuardConfig(
            length_m=2 * HL,
            width_m=2 * HW,
            padding_m=0.04,
            sideways=True,
            max_vel_y=0.15,
        )
    )


def _target(bearing_deg, dist=1.0):
    b = math.radians(bearing_deg)
    return Pose2D(dist * math.cos(b), dist * math.sin(b), 0.0)


def _line(x0, y0, x1, y1):
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.03))
    return [
        [x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)] for i in range(n)
    ]


def _boxed_like_tracer2a():
    """Furniture 6 cm off the right-rear flank, a cabinet 22 cm past the nose
    on the right, a wall 25 cm behind; open to the left."""
    return np.array(
        _line(-0.35, -HW - 0.06, -0.10, -HW - 0.06)
        + _line(HL + 0.22, -0.5, HL + 0.22, 0.05)
        + _line(-HL - 0.25, -0.5, -HL - 0.25, 0.3)
    )


def _pocket(width=0.85):
    """Nose-in: walls each side and across the nose, open 0.3 m behind center."""
    h = width / 2
    return np.array(
        _line(-0.3, h, 1.2, h) + _line(-0.3, -h, 1.2, -h) + _line(1.2, -h, 1.2, h)
    )


def _run(pts, bearing, ticks=1600, dt=0.05, guard=None):
    """Follow the guard's answers to a blocked turn with ideal kinematics.

    Returns (final pose, closest approach of the body to any point, seconds).
    """
    g = guard if guard is not None else _guard()
    target = _target(bearing)
    pose = START
    closest = math.inf
    for i in range(ticks):
        want = conv_bearing(pose, target)
        if abs(want) <= math.radians(20.0):
            return pose, closest, i * dt
        res = g.guard(
            pose,
            0.0,
            math.copysign(0.6, want),
            pts,
            target=target,
            max_dist_m=3.0,
            plan=True,
        )
        th = pose.theta + res.vtheta * dt
        c, s = math.cos(th), math.sin(th)
        pose = Pose2D(
            pose.x + (res.vx * c - res.vy * s) * dt,
            pose.y + (res.vx * s + res.vy * c) * dt,
            th,
        )
        here = np.array([[pose.x, pose.y, pose.theta]])
        closest = min(closest, float(_rect_dist(here, pts, HL, HW).min()))
    return pose, closest, ticks * dt


def conv_bearing(pose, target):
    a = math.atan2(target.y - pose.y, target.x - pose.x) - pose.theta
    return math.atan2(math.sin(a), math.cos(a))


def test_leg_beside_the_flank_backs_clear_then_turns():
    pts = np.array([[0.05, -HW - 0.08]])
    plan = plan_maneuver(_guard(), START, pts, _target(130))
    assert [s.kind for s in plan] == [BACK, LEFT]
    assert plan[0].amount <= 0.5 and plan[1].amount >= math.radians(90)


def test_nose_against_a_desk_backs_off_before_turning():
    desk = np.array(_line(HL + 0.015, -0.6, HL + 0.015, 0.6))
    for bearing in (84, -84, 150):
        plan = plan_maneuver(_guard(), START, desk, _target(bearing))
        assert plan[0].kind == BACK, bearing
        assert plan[-1].kind == (LEFT if bearing > 0 else RIGHT), bearing


def test_pocket_reverses_out_and_does_not_turn_inside():
    plan = plan_maneuver(_guard(), START, _pocket(), _target(180))
    assert plan[0].kind == BACK and plan[0].amount >= 0.5
    assert all(s.kind != FORWARD for s in plan)


def test_boxed_in_like_tracer2a_finds_a_multi_point_way_out():
    # Live tracer2a (1.3.1-rc3): 30 s shuffling 13 cm forward and back, no
    # turn at all, with open floor on the left.
    plan = plan_maneuver(_guard(), START, _boxed_like_tracer2a(), _target(94))
    assert plan is not None
    kinds = {s.kind for s in plan}
    # It has to turn the "wrong" way and back up at some point.
    assert RIGHT in kinds and BACK in kinds and plan[-1].kind == LEFT


def test_no_plan_when_boxed_on_every_side():
    box = np.array(
        _line(-0.5, 0.36, 0.5, 0.36)
        + _line(-0.5, -0.36, 0.5, -0.36)
        + _line(0.44, -0.36, 0.44, 0.36)
        + _line(-0.44, -0.36, -0.44, 0.36)
    )
    assert plan_maneuver(_guard(), START, box, _target(90)) is None


def test_search_is_fast_enough_for_the_control_loop():
    # Worst case: room to shuffle but closed all round, so the whole reachable
    # space is searched and nothing is found.
    w, length = 1.0, 1.6
    box = np.array(
        _line(-length / 2, w / 2, length / 2, w / 2)
        + _line(-length / 2, -w / 2, length / 2, -w / 2)
        + _line(length / 2, -w / 2, length / 2, w / 2)
        + _line(-length / 2, -w / 2, -length / 2, w / 2)
    )
    g = _guard()
    plan_maneuver(g, START, box, _target(90, 3.0))  # warm numpy
    t = time.perf_counter()
    for pts in (box, _boxed_like_tracer2a(), _pocket()):
        plan_maneuver(g, START, pts, _target(90, 3.0))
    assert time.perf_counter() - t < 1.5  # ~0.1 s on a laptop


@pytest.mark.parametrize(
    "name,bearing",
    [("flank", 130), ("desk", 84), ("pocket", 180), ("boxed", 94), ("boxed", 150)],
)
def test_following_the_plan_turns_to_the_route_without_touching(name, bearing):
    pts = {
        "flank": np.array([[0.05, -HW - 0.08]]),
        "desk": np.array(_line(HL + 0.015, -0.6, HL + 0.015, 0.6)),
        "pocket": _pocket(),
        "boxed": _boxed_like_tracer2a(),
    }[name]
    start_gap = float(_rect_dist(np.array([[0.0, 0.0, 0.0]]), pts, HL, HW).min())
    pose, closest, seconds = _run(pts, bearing)
    assert abs(conv_bearing(pose, _target(bearing))) <= math.radians(20.0), seconds
    # Never closer than it started, less 1 cm, and never touching.
    assert closest >= min(start_gap, 0.04) - 0.01
    assert seconds < 60.0


def test_veto_calls_do_not_disturb_a_running_maneuver():
    pts = _boxed_like_tracer2a()
    g = _guard()
    target = _target(94)
    first = g.guard(START, 0.0, 0.6, pts, target=target, max_dist_m=3.0, plan=True)
    assert first.state == "maneuver" and g.maneuver.active
    left = g.maneuver.plan
    # The final gate re-checks commands with plan=False, forward ones too.
    g.guard(START, 0.12, 0.0, pts, max_dist_m=3.0, allow_steer=False)
    g.guard(START, 0.0, 0.3, pts, max_dist_m=3.0, allow_steer=False)
    assert g.maneuver.active and g.maneuver.plan == left
    # The follower driving forward again ends it.
    g.guard(START, 0.2, 0.0, np.empty((0, 2)), target=target, plan=True)
    assert not g.maneuver.active


def test_turn_direction_is_kept_when_the_route_is_nearly_behind():
    # Live tracer2a and the boxed-in sim: with the lookahead point almost
    # straight behind, its bearing flipped between +160 and -153 degrees and
    # the follower reversed its turn each time, rocking 2 degrees for good.
    from src.nav.control.controller import FollowerConfig, pursuit_command
    from src.nav.motion.simple_motion import DriveCommand

    cfg = FollowerConfig()
    here = Pose2D(0.0, 0.0, 0.0)
    turning_left = DriveCommand(0.0, 0.0, 0.5, False)
    behind_right = Pose2D(-1.0, -0.4, 0.0)  # bearing about -158 degrees
    cmd, rotating = pursuit_command(
        here, behind_right, cfg=cfg, rotate_active=True, prev_cmd=turning_left
    )
    assert rotating and cmd.vx == 0.0 and cmd.vtheta > 0.0
    # From rest, or for a turn under 135 degrees, the nearer way is taken.
    cmd, _ = pursuit_command(here, behind_right, cfg=cfg, rotate_active=True)
    assert cmd.vtheta < 0.0
    side_right = Pose2D(0.0, -1.0, 0.0)  # bearing -90 degrees
    cmd, _ = pursuit_command(
        here, side_right, cfg=cfg, rotate_active=True, prev_cmd=turning_left
    )
    assert cmd.vtheta < 0.0


def test_route_passing_close_to_an_obstacle_still_gets_a_maneuver():
    # Live tracer2a (1.3.1-rc4): nose 7.6 cm from furniture, route 74 degrees
    # to the right through a gap, open floor behind. A check that refused to
    # plan toward a lookahead point within half a body width of any obstacle
    # (it was 20 cm from one) left the robot at zero command for 30 s.
    ahead = _line(HL + 0.076, -0.5, HL + 0.076, 0.5)
    target = _target(-74, 0.6)
    beside_route = [[target.x + 0.2, target.y]]
    pts = np.array(ahead + beside_route)
    g = _guard()
    res = g.guard(START, 0.0, -0.6, pts, target=target, max_dist_m=4.0, plan=True)
    assert res.state == "maneuver" and g.maneuver.active
    assert res.vx < 0.0  # backs away from the furniture first
    pose, closest = START, math.inf
    for _ in range(1200):
        want = conv_bearing(pose, target)
        if abs(want) <= math.radians(20.0):
            break
        res = g.guard(
            pose, 0.0, math.copysign(0.6, want), pts, target=target, plan=True
        )
        th = pose.theta + res.vtheta * 0.05
        pose = Pose2D(
            pose.x + res.vx * math.cos(th) * 0.05,
            pose.y + res.vx * math.sin(th) * 0.05,
            th,
        )
        here = np.array([[pose.x, pose.y, pose.theta]])
        closest = min(closest, float(_rect_dist(here, pts, HL, HW).min()))
    assert abs(conv_bearing(pose, target)) <= math.radians(20.0)
    assert closest >= 0.03


def test_a_half_run_maneuver_is_dropped_when_the_follower_stops_turning():
    pts = _boxed_like_tracer2a()
    target = _target(94)
    for vx, w in ((0.0, 0.0), (-0.05, 0.0), (0.2, 0.0)):
        g = _guard()
        g.guard(START, 0.0, 0.6, pts, target=target, max_dist_m=3.0, plan=True)
        assert g.maneuver.active
        # At the goal (zero), the short reverse there, or driving on.
        g.guard(START, vx, w, np.empty((0, 2)), target=target, plan=True)
        assert not g.maneuver.active, (vx, w)


def test_plan_description_for_logs():
    from src.nav.control.maneuver import Segment, describe

    plan = [Segment(BACK, 0.15), Segment(RIGHT, math.radians(70))]
    assert describe(plan) == "back 15 cm, right 70 deg"


# --- searching without holding up the control loop (G2-Genie, 2026-12-09) ---


@dataclass
class _Part:
    x_min: float
    x_max: float
    y_min: float
    y_max: float


class _Arms:
    """Two arms held out past the nose, as robot_body reports them."""

    version = 1

    def parts(self):
        return [
            _Part(0.15, 0.55, 0.18, 0.36),
            _Part(0.15, 0.55, -0.36, -0.18),
        ]


def _all_points_at_once(guard, x, y, th, pts):
    """How a position's moves were checked before: against every point at once."""
    cfg = guard.cfg
    pose = Pose2D(x, y, th)
    t_margin, r_margin = maneuver._margins(guard)
    step, turn = maneuver.STEP_M + t_margin, maneuver.STEP_RAD + r_margin
    fwd = _arc_poses(pose, 1.0, 0.0, step, cfg.step_m)
    back = _arc_poses(pose, -1.0, 0.0, step, cfg.step_m)
    left = _rot_poses(pose, 1.0, turn, cfg.rot_step_rad)
    right = _rot_poses(pose, -1.0, turn, cfg.rot_step_rad)
    slides = maneuver._slide_speed(guard) > 0.0
    lin_poses = [fwd, back]
    if slides:
        lin_poses.append(_twist_poses(pose, 0.0, 1.0, 0.0, step, cfg.step_m))
        lin_poses.append(_twist_poses(pose, 0.0, -1.0, 0.0, step, cfg.step_m))
    far, near, floor = guard._split(pose, pts)
    lin = guard._hits(np.concatenate(lin_poses), far, near, floor)
    p_rot = min(cfg.rot_padding_m, cfg.padding_m)
    if abs(p_rot - cfg.padding_m) > 1e-9:
        far, near, floor = guard._split(pose, pts, p_rot)
    rot = guard._hits(np.concatenate([left, right]), far, near, floor, p_rot)
    nf, nl = len(fwd), len(left)
    return (
        not lin[:nf].any(),
        not lin[nf : 2 * nf].any(),
        not rot[:nl].any(),
        not rot[nl:].any(),
        slides and not lin[2 * nf : 3 * nf].any(),
        slides and not lin[3 * nf :].any(),
    )


@pytest.mark.parametrize(
    "arms,rot_padding,sideways",
    [
        (False, 0.04, False),
        (True, 0.04, False),
        (True, 0.02, False),
        (False, 0.04, True),
        (True, 0.02, True),
    ],
)
def test_moves_checked_a_few_points_at_a_time_match_all_at_once(
    arms, rot_padding, sideways
):
    rng = np.random.default_rng(11)
    g = FootprintGuard(
        GuardConfig(
            length_m=2 * HL,
            width_m=2 * HW,
            padding_m=0.04,
            rot_padding_m=rot_padding,
            sideways=sideways,
            max_vel_y=0.15 if sideways else 0.0,
        ),
        body=_Arms() if arms else None,
    )
    seen = set()
    for i in range(400):
        # Mostly a few dozen points; sometimes hundreds, past one group.
        n = int(rng.integers(0, 40)) if i % 5 else int(rng.integers(300, 700))
        pts = rng.uniform(-1.3, 1.3, size=(n, 2))
        x, y = rng.uniform(-0.2, 0.2, size=2)
        th = float(rng.uniform(-math.pi, math.pi))
        got = maneuver._moves_free(g, float(x), float(y), th, pts)
        assert got == _all_points_at_once(g, float(x), float(y), th, pts)
        seen.add(got)
    assert len(seen) >= 4  # the scenes exercise both answers for each move


def test_plans_are_the_same_as_checking_all_points_at_once(monkeypatch):
    arms = FootprintGuard(
        GuardConfig(length_m=2 * HL, width_m=2 * HW, padding_m=0.04), body=_Arms()
    )
    cases = [
        (_guard(), np.array([[0.05, -HW - 0.08]]), _target(130)),
        (_guard(), np.array(_line(HL + 0.015, -0.6, HL + 0.015, 0.6)), _target(-84)),
        (_guard(), _pocket(), _target(180)),
        (_guard(), _boxed_like_tracer2a(), _target(94)),
        (arms, _boxed_like_tracer2a(), _target(94)),
        (
            arms,
            np.array(_line(0.9, -0.5, 0.9, 0.5) + _line(-0.6, -0.55, 0.9, -0.55)),
            _target(-60),
        ),
    ]
    now = [plan_maneuver(g, START, pts, t) for g, pts, t in cases]
    monkeypatch.setattr(maneuver, "_moves_free", _all_points_at_once)
    before = [plan_maneuver(g, START, pts, t) for g, pts, t in cases]
    assert now == before
    assert sum(p is not None for p in now) >= 5


def test_search_stays_quick_while_another_thread_is_busy():
    # NumPy lets other threads run during work on more than 500 elements and
    # then waits out a busy thread's 5 ms switch interval. Checked against all
    # the points at once, this search took over a minute beside one busy
    # thread on a laptop; G2-Genie's SLAM is that thread.
    w, length = 1.0, 1.6
    box = np.array(
        _line(-length / 2, w / 2, length / 2, w / 2)
        + _line(-length / 2, -w / 2, length / 2, -w / 2)
        + _line(length / 2, -w / 2, length / 2, w / 2)
        + _line(-length / 2, -w / 2, -length / 2, w / 2)
    )
    stop = threading.Event()

    def busy():
        x = 0
        while not stop.is_set():
            for i in range(10000):
                x += i * i

    worker = threading.Thread(target=busy, daemon=True)
    worker.start()
    try:
        t = time.perf_counter()
        plan_maneuver(_guard(), START, box, _target(90, 3.0))
        took = time.perf_counter() - t
    finally:
        stop.set()
        worker.join()
    assert took < 10.0


def test_a_search_run_in_slices_finds_the_same_plan():
    pts, target = _boxed_like_tracer2a(), _target(94)
    whole = plan_maneuver(_guard(), START, pts, target)
    search = ManeuverSearch(_guard(), START, pts, target)
    calls = 1
    while not search.run(0.0):  # one position per call
        calls += 1
    assert calls > 10 and search.plan == whole


def test_the_robot_stands_still_while_a_search_carries_on(monkeypatch):
    monkeypatch.setattr(ManeuverRunner, "SEARCH_TICK_S", 0.0)
    pts, target = _boxed_like_tracer2a(), _target(94)
    expected = plan_maneuver(_guard(), START, pts, target)
    g = _guard()
    ticks = 0
    while True:
        res = g.guard(START, 0.0, 0.6, pts, target=target, max_dist_m=3.0, plan=True)
        ticks += 1
        if not g.maneuver.searching:
            break
        assert (res.vx, res.vtheta, res.state) == (0.0, 0.0, "maneuver")
    assert ticks > 10
    assert g.maneuver.active and g.maneuver.plan == expected
    assert res.state == "maneuver" and (res.vx, res.vtheta) != (0.0, 0.0)


def test_a_search_that_runs_too_long_is_given_up(monkeypatch):
    monkeypatch.setattr(ManeuverRunner, "SEARCH_TICK_S", 0.0)
    monkeypatch.setattr(ManeuverRunner, "SEARCH_MAX_S", 0.0)
    g = _guard()
    res = g.guard(
        START,
        0.0,
        0.6,
        _boxed_like_tracer2a(),
        target=_target(94),
        max_dist_m=3.0,
        plan=True,
    )
    assert not g.maneuver.searching and not g.maneuver.active
    assert res.state != "maneuver"


def test_a_search_starts_again_from_a_new_place(monkeypatch):
    monkeypatch.setattr(ManeuverRunner, "SEARCH_TICK_S", 0.0)
    pts, target = _boxed_like_tracer2a(), _target(94)
    runner, g = ManeuverRunner(), _guard()
    assert runner.start(g, START, pts, target) == (0.0, 0.0, 0.0)
    first = runner._search
    assert runner.start(g, START, pts, target) == (0.0, 0.0, 0.0)
    assert runner._search is first and first.expansions == 2
    runner.start(g, Pose2D(-0.06, 0.0, 0.0), pts, target)
    assert runner._search is not first


def test_a_search_is_dropped_when_it_is_no_longer_needed(monkeypatch):
    monkeypatch.setattr(ManeuverRunner, "SEARCH_TICK_S", 0.0)
    pts, target = _boxed_like_tracer2a(), _target(94)
    g = _guard()
    g.guard(START, 0.0, 0.6, pts, target=target, max_dist_m=3.0, plan=True)
    assert g.maneuver.searching
    # Whatever blocked the turn has gone: turn.
    res = g.guard(START, 0.0, 0.6, np.empty((0, 2)), target=target, plan=True)
    assert res.state == "clear" and res.vtheta == 0.6 and not g.maneuver.searching
    # The follower drives on instead.
    g.guard(START, 0.0, 0.6, pts, target=target, max_dist_m=3.0, plan=True)
    assert g.maneuver.searching
    g.guard(START, 0.2, 0.0, np.empty((0, 2)), target=target, plan=True)
    assert not g.maneuver.searching


def _wall_along_left_flank(gap=0.03):
    """A wall the whole length of the body, ``gap`` off its left side."""
    return np.array(_line(-1.2, HW + gap, 1.2, HW + gap))


def test_a_base_that_slides_steps_off_a_wall_to_turn():
    # Both turns swing a corner into the wall and driving along it never
    # leaves it: a differential base has no way to face the route.
    wall = _wall_along_left_flank()
    assert plan_maneuver(_guard(), START, wall, _target(-90)) is None
    plan = plan_maneuver(_sliding_guard(), START, wall, _target(-90))
    assert plan is not None
    assert plan[0].kind == SLIDE_RIGHT and plan[-1].kind == RIGHT
    assert SLIDE_LEFT not in {s.kind for s in plan}


def test_slides_are_only_planned_for_a_base_that_slides():
    for pts, bearing in (
        (np.array([[0.05, -HW - 0.08]]), 130),
        (np.array(_line(HL + 0.015, -0.6, HL + 0.015, 0.6)), -84),
        (_boxed_like_tracer2a(), 94),
    ):
        plan = plan_maneuver(_guard(), START, pts, _target(bearing))
        assert plan is not None
        assert not {SLIDE_LEFT, SLIDE_RIGHT} & {s.kind for s in plan}


def test_a_planned_slide_is_driven_without_touching_the_wall():
    wall = _wall_along_left_flank()
    pose, closest, seconds = _run(wall, -90, guard=_sliding_guard())
    assert abs(conv_bearing(pose, _target(-90))) <= math.radians(20.0)
    assert closest > 0.0 and seconds < 40.0
    # It moved off the wall rather than scraping along it.
    assert pose.y < -0.05


def test_describe_names_slides():
    plan = [
        maneuver.Segment(SLIDE_RIGHT, 0.15),
        maneuver.Segment(RIGHT, math.radians(90.0)),
    ]
    assert describe(plan) == "slide right 15 cm, right 90 deg"
