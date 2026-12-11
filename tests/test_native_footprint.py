"""The footprint guard's geometry in C (src/native/footprint.c).

The NumPy code it replaced took its cosines, sines and hypot from the
platform's math library, so its results differed in the last bit between
macOS and Linux. The C takes the same cosines and sines and calls the same
hypot, and matched it on each platform (every call of the nav tests, and
generated scenes on macOS arm64, Linux arm64 and Linux amd64). These tests
use cases whose answers are exact everywhere.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

from src import native
from src.nav.control import footprint_guard as fg
from src.nav.types import Pose2D


class _Part:
    def __init__(self, x0, x1, y0, y1):
        self.x_min, self.x_max, self.y_min, self.y_max = x0, x1, y0, y1


class _Body:
    version = 1

    def __init__(self, *parts):
        self._parts = [_Part(*p) for p in parts]

    def parts(self):
        return self._parts


def _guard(*parts, padding=0.05):
    cfg = fg.GuardConfig(length_m=0.4, width_m=0.2, padding_m=padding)
    return fg.FootprintGuard(cfg, body=_Body(*parts) if parts else None)


def _along_x(n=11, step=0.1):
    """Poses at x = 0, 0.1, ... facing +x."""
    return np.array([[i * step, 0.0, 0.0] for i in range(n)])


def _hit_poses(hit):
    return np.flatnonzero(hit).tolist()


# -- the shapes ---------------------------------------------------------------


def test_inside_the_rectangle_includes_its_edge():
    pose = np.array([[0.0, 0.0, 0.0]])
    pts = np.array([[0.5, 0.25], [0.5, -0.25], [0.51, 0.0], [0.0, 0.26], [0.0, 0.0]])
    assert fg._inside(pose, pts, 0.5, 0.25).tolist() == [
        [True, True, False, False, True]
    ]


def test_inside_turns_with_the_pose():
    # Facing +y: a point 0.4 m ahead is inside a 1 m long base, one 0.4 m to
    # the side is outside a 0.5 m wide one.
    pose = np.array([[1.0, 2.0, math.pi / 2]])
    pts = np.array([[1.0, 2.4], [1.4, 2.0]])
    assert fg._inside(pose, pts, 0.5, 0.25).tolist() == [[True, False]]


def test_distance_from_the_rectangle():
    pose = np.array([[0.0, 0.0, 0.0]])
    pts = np.array([[4.0, 4.5], [2.0, 0.0], [0.5, 0.2], [-4.0, -0.5]])
    d = fg._rect_dist(pose, pts, 1.0, 0.5)[0]
    assert d.tolist() == [5.0, 1.0, 0.0, 3.0]


def test_body_frame_coordinates():
    bx, by = fg._to_body(np.array([[1.0, 2.0, 0.0], [1.0, 2.0, math.pi]]), [[3.0, 2.5]])
    assert (bx[0, 0], by[0, 0]) == (2.0, 0.5)
    assert bx[1, 0] == pytest.approx(-2.0) and by[1, 0] == pytest.approx(-0.5)


def test_inside_a_part_grown_by_the_padding():
    parts = np.array([[0.5, 1.0, -0.1, 0.1]])
    # The middle; 0.05 m past the front, behind the back, beside a side.
    bx = np.array([0.75, 1.05, 0.45, 0.75])
    by = np.array([0.0, 0.0, 0.0, 0.15])
    assert fg._parts_inside(bx, by, parts, 0.06).tolist() == [True, True, True, True]
    assert fg._parts_inside(bx, by, parts, 0.04).tolist() == [True, False, False, False]


def test_signed_distance_to_a_part():
    parts = np.array([[0.5, 1.0, -0.1, 0.1], [-1.0, -0.5, -0.1, 0.1]])
    bx = np.array([0.75, 1.5, -1.5])
    by = np.array([0.0, 0.0, 0.0])
    # Inside: minus the depth to the nearest edge. Outside: the gap to the
    # nearest part, here 0.5 m to either.
    assert fg._parts_signed_dist(bx, by, parts).tolist() == [-0.1, 0.5, 0.5]
    assert fg._parts_signed_dist(bx, by, np.empty((0, 4))).tolist() == [math.inf] * 3


# -- whether a pose collides --------------------------------------------------


def test_a_far_point_blocks_the_poses_whose_padded_base_holds_it():
    guard = _guard()  # base 0.4 x 0.2 m, padding 0.05 m
    far = np.array([[0.8, 0.0]])
    hit = guard._hits(_along_x(), far, np.empty((0, 2)), np.empty((0, 2)))
    # Within 0.2 + 0.05 m of the point: x = 0.6 to 1.0.
    assert _hit_poses(hit) == [6, 7, 8, 9, 10]


def test_a_near_point_blocks_only_coming_closer_than_its_floor():
    guard = _guard()
    near = np.array([[0.5, 0.2]])
    # 0.1 m to the side of the base's edge; floor 0.25 m: blocked where the
    # base comes within 0.25 m, |0.5 - x| < 0.2 + sqrt(0.25^2 - 0.1^2).
    hit = guard._hits(_along_x(), np.empty((0, 2)), near, np.array([[0.25, np.nan]]))
    assert _hit_poses(hit) == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    # With no floor for the base it is judged like a far point.
    hit = guard._hits(_along_x(), np.empty((0, 2)), near, np.array([[np.nan, np.nan]]))
    assert _hit_poses(hit) == []


def test_a_near_point_may_stay_exactly_at_its_floor():
    guard = _guard()
    here = np.array([[0.0, 0.0, 0.0]])
    near = np.array([[0.5, 0.2]])
    at_floor = fg._rect_dist(here, near, guard._hl, guard._hw)[0, 0]
    none = np.empty((0, 2))
    assert not guard._hits(here, none, near, np.array([[at_floor, np.nan]]))[0]
    assert guard._hits(here, none, near, np.array([[at_floor * 1.001, np.nan]]))[0]


def test_a_near_point_without_a_floor_is_judged_against_the_padded_base():
    guard = _guard()  # base reaches 0.2 m ahead, padding 0.05 m
    here = np.array([[0.0, 0.0, 0.0]])
    near = np.array([[0.23, 0.0]])
    assert guard._hits(here, np.empty((0, 2)), near, np.array([[np.nan, np.nan]]))[0]


def test_a_part_reaching_ahead_blocks_sooner():
    arm = (0.2, 0.6, -0.05, 0.05)
    far = np.array([[1.0, 0.0]])
    none = np.empty((0, 2))
    assert _hit_poses(_guard()._hits(_along_x(), far, none, none)) == [8, 9, 10]
    # The arm reaches 0.6 + 0.05 m ahead: from x = 0.4.
    hit = _guard(arm)._hits(_along_x(), far, none, none)
    assert _hit_poses(hit) == [4, 5, 6, 7, 8, 9, 10]


def test_a_near_point_by_a_part_may_not_get_deeper():
    arm = (0.2, 0.6, -0.15, 0.15)
    guard = _guard(arm)
    near = np.array([[0.25, 0.0]])  # inside the arm, 0.05 m from its back edge
    backing = np.array([[-0.02 * i, 0.0, 0.0] for i in range(4)])
    forward = np.array([[0.02 * i, 0.0, 0.0] for i in range(4)])
    # Floors: -0.05 m for the arm; none the base can break (it is outside it).
    floor = np.array([[-1.0, -0.05]])
    # Backing up takes the point deeper into the arm; driving on, less deep.
    assert _hit_poses(guard._hits(backing, np.empty((0, 2)), near, floor)) == [1, 2, 3]
    assert _hit_poses(guard._hits(forward, np.empty((0, 2)), near, floor)) == []
    # With the base's own floor (0.04 m; it is 0.05 m away), driving on
    # brings the base too close.
    base_too = np.array([[0.04, -0.05]])
    assert _hit_poses(guard._hits(forward, np.empty((0, 2)), near, base_too)) == [
        1,
        2,
        3,
    ]


def test_split_drops_the_robots_own_returns_and_floors_the_near_ones():
    guard = _guard()
    pts = np.array([[0.1, 0.0], [0.23, 0.0], [1.0, 0.0]])
    far, near, floor = guard._split(Pose2D(0.0, 0.0, 0.0), pts)
    assert far.tolist() == [[1.0, 0.0]]
    assert near.tolist() == [[0.23, 0.0]]
    # 0.03 m from the base, less near_slack_m (0.01), not under min_gap_m.
    assert floor[0, 0] == pytest.approx(0.02) and math.isnan(floor[0, 1])


def test_nearest_point_to_the_body():
    pts = np.array([[0.5, 0.0], [0.0, 1.0]])
    assert _guard().nearest(Pose2D(0.0, 0.0, 0.0), pts) == pytest.approx(
        (0.3, 0.5, 0.0)
    )
    # An arm out to 0.45 m comes within 0.05 m of the first point.
    arm = (0.2, 0.45, -0.05, 0.05)
    d, x, y = _guard(arm).nearest(Pose2D(0.0, 0.0, 0.0), pts)
    assert (d, x, y) == pytest.approx((0.05, 0.5, 0.0))


def test_the_guards_calls_keep_the_interpreter_lock():
    # Short and many: handing the lock back after each one is what stalled a
    # maneuver search while another thread was busy.
    assert isinstance(native._HELD, ctypes.PyDLL)
    assert not isinstance(native._LIB, ctypes.PyDLL)
