"""The guard with parts of the body that reach past the base: an arm held out."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from src.nav.control import escape
from src.nav.control.footprint_guard import FootprintGuard, GuardConfig
from src.nav.types import Pose2D
from src.robot_body.live import Part

L, W = 0.6, 0.5
HL, HW = L / 2, W / 2
ORIGIN = Pose2D(0.0, 0.0, 0.0)
# An arm held straight out in front, 0.4 m past the bumper, 10 cm wide, up high.
ARM = Part("arm", 0.2, 0.7, -0.05, 0.05, 0.7, 0.9)


@dataclass
class _Body:
    parts_now: tuple = ()
    version: int = 1

    def parts(self):
        return self.parts_now

    def move(self, *parts):
        self.parts_now = parts
        self.version += 1


def _guard(body=None) -> FootprintGuard:
    return FootprintGuard(GuardConfig(length_m=L, width_m=W, padding_m=0.04), body=body)


def _wall(x0, y0, x1, y1, step=0.02) -> np.ndarray:
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step))
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def test_the_arm_stops_the_robot_before_it_reaches_a_wall():
    wall = _wall(1.0, -0.5, 1.0, 0.5)
    base_only = _guard().free_distance(ORIGIN, 0.3, 0.0, wall, 0.8)
    with_arm = _guard(_Body((ARM,))).free_distance(ORIGIN, 0.3, 0.0, wall, 0.8)
    assert base_only == pytest.approx(1.0 - HL - 0.04, abs=0.03)
    assert with_arm == pytest.approx(1.0 - 0.7 - 0.04, abs=0.03)
    res = _guard(_Body((ARM,))).guard(
        ORIGIN, 0.4, 0.0, _wall(0.75, -0.5, 0.75, 0.5), allow_steer=False
    )
    assert res.vx == 0.0 and res.state == "blocked"


def test_a_turn_sweeps_the_arm_through_what_is_beside_it():
    # A post ahead and to the left, 0.56 m out: clear of the base's turn (its
    # corners reach 0.39 m), not of the arm's (0.7 m), 22 deg into the turn.
    post = np.array([[0.5, 0.25]])
    assert math.isinf(_guard().free_rotation(ORIGIN, 1.0, post))
    blocked_at = _guard(_Body((ARM,))).free_rotation(ORIGIN, 1.0, post)
    assert blocked_at < 0.6
    # Turning away from it is still free.
    assert math.isinf(_guard(_Body((ARM,))).free_rotation(ORIGIN, -1.0, post))


def test_something_under_the_arm_may_be_left_but_the_base_may_not_reach_it():
    # A box on the floor under the outstretched arm.
    box = np.array([[0.5, 0.0]])
    g = _guard(_Body((ARM,)))
    # Backing away is free.
    assert math.isinf(g.free_distance(ORIGIN, -0.3, 0.0, box, 0.8))
    # Forward, the arm passes over it, but the base stops short of it.
    fwd = g.free_distance(ORIGIN, 0.3, 0.0, box, 0.8)
    assert fwd == pytest.approx(0.5 - HL - 0.04, abs=0.03)


def test_no_parts_or_parts_inside_the_base_change_nothing():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1.2, 1.2, size=(400, 2))
    pts = pts[(np.abs(pts[:, 0]) > HL) | (np.abs(pts[:, 1]) > HW)]
    plain = _guard()
    inside = _guard(_Body((Part("torso", -0.1, 0.1, -0.1, 0.1, 0.3, 1.2),)))
    for g in (plain, inside):
        assert len(g.parts) == (0 if g is plain else 0)
    for v, w in ((0.3, 0.0), (0.3, 0.6), (-0.2, 0.0)):
        assert plain.free_distance(ORIGIN, v, w, pts, 0.8) == inside.free_distance(
            ORIGIN, v, w, pts, 0.8
        )
    for sign in (1.0, -1.0):
        assert plain.free_rotation(ORIGIN, sign, pts) == inside.free_rotation(
            ORIGIN, sign, pts
        )
    assert plain.reach_m == inside.reach_m == pytest.approx(math.hypot(HL, HW))


def test_extents_follow_the_arm_as_it_moves():
    body = _Body((ARM,))
    g = _guard(body)
    assert g.front_m == pytest.approx(0.7)
    assert g.half_width_m == pytest.approx(HW)
    assert g.reach_m == pytest.approx(math.hypot(0.7, 0.05))
    # Swung out to the left side.
    body.move(Part("arm", -0.05, 0.05, 0.2, 0.75, 0.7, 0.9))
    assert g.front_m == pytest.approx(HL)
    assert g.half_width_m == pytest.approx(0.75)
    # Folded back over the base: nothing past it.
    body.move(Part("arm", -0.1, 0.2, -0.05, 0.05, 0.7, 0.9))
    assert len(g.parts) == 0
    assert g.front_m == pytest.approx(HL)


def test_the_nearest_point_counts_the_arm():
    g = _guard(_Body((ARM,)))
    d, x, y = g.nearest(ORIGIN, np.array([[0.8, 0.0], [-0.6, 0.0]]))
    assert d == pytest.approx(0.1)
    assert (x, y) == pytest.approx((0.8, 0.0))


def test_a_reverse_with_an_arm_behind_needs_the_whole_body_clear():
    # An arm held out behind; a wall 15 cm past its end. The rear cone from the
    # base's origin sees the wall 0.85 m back and would allow a reverse.
    arm_back = Part("arm", -0.7, -0.2, -0.05, 0.05, 0.7, 0.9)
    wall = _wall(-0.85, -0.5, -0.85, 0.5)
    g = _guard(_Body((arm_back,)))
    assert not escape.rectangle_rear_open(g, ORIGIN, wall, distance_m=0.35)
    assert not escape.reverse_clear(
        pose=ORIGIN, scan=None, robot_radius_m=0.3, guard=g, guard_pts=wall
    )
    plain = _guard()
    assert escape.rectangle_rear_open(plain, ORIGIN, wall, distance_m=0.35)
