"""The lost filter: a particle filter that finds a robot with no pose, as it drives."""

from __future__ import annotations

import hashlib
import math
from typing import List, Optional, Tuple

import numpy as np

from src.geom import conversions as conv
from src.nav.localize.global_localize import OccupancyMap
from src.slam_builtin.lost_filter import (
    CHECKING,
    CONFIRMING,
    FINDING,
    WATCHING,
    LostFilter,
    _kld_needs,
    distance_field,
)

Box = Tuple[float, float, float, float]  # x0, y0, x1, y1

RES = 0.05
# A 14 m x 4 m room. With a cabinet in one corner and a partition halfway
# across it looks different from every place in it; bare, it looks the same
# turned half a turn. (Small features are not enough: a pillar and the
# cabinet left a third of the particles on the half-turned twin.)
ROOM: Box = (-7.0, -2.0, 7.0, 2.0)
FEATURES: List[Box] = [(5.5, 1.2, 6.5, 2.0), (-1.0, -2.0, -0.8, -0.4)]
START = conv.Pose2D(-6.0, 0.3, 0.0)


def _occupancy(boxes: List[Box]) -> OccupancyMap:
    x0, y0, x1, y1 = ROOM
    ox, oy = x0 - 1.0, y0 - 1.0
    w = int(round((x1 - x0 + 2.0) / RES))
    h = int(round((y1 - y0 + 2.0) / RES))
    xs = ox + (np.arange(w) + 0.5) * RES
    ys = oy + (np.arange(h) + 0.5) * RES
    gx, gy = np.meshgrid(xs, ys)
    grid = np.full((h, w), -1, dtype=np.int16)
    inside = (gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)
    grid[inside] = 0
    walls = inside & (
        (gx < x0 + RES) | (gx > x1 - RES) | (gy < y0 + RES) | (gy > y1 - RES)
    )
    for bx0, by0, bx1, by1 in boxes:
        walls |= (gx >= bx0) & (gx <= bx1) & (gy >= by0) & (gy <= by1)
    grid[walls] = 100
    return OccupancyMap(grid=grid, resolution=RES, origin_x=ox, origin_y=oy)


def _ray_box(px, py, dx, dy, box: Box) -> np.ndarray:
    """Distance along each ray to a solid box (inf when it misses)."""
    x0, y0, x1, y1 = box
    with np.errstate(divide="ignore", invalid="ignore"):
        tx0, tx1 = (x0 - px) / dx, (x1 - px) / dx
        ty0, ty1 = (y0 - py) / dy, (y1 - py) / dy
    tmin = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
    tmax = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
    return np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)


def _scan(pose: conv.Pose2D, boxes: List[Box]) -> conv.LaserScan2D:
    angles = -math.pi + np.arange(360) * (2 * math.pi / 360)
    dx, dy = np.cos(angles + pose.theta), np.sin(angles + pose.theta)
    x0, y0, x1, y1 = ROOM
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 0, (x1 - pose.x) / dx, (x0 - pose.x) / dx)
        ty = np.where(dy > 0, (y1 - pose.y) / dy, (y0 - pose.y) / dy)
    r = np.minimum(
        np.where(np.isfinite(tx), tx, np.inf), np.where(np.isfinite(ty), ty, np.inf)
    )
    for box in boxes:
        r = np.minimum(r, _ray_box(pose.x, pose.y, dx, dy, box))
    return conv.LaserScan2D(r, -math.pi, 2 * math.pi / 360, 0.05, 25.0)


def _drive(
    filt: LostFilter,
    boxes: List[Box],
    *,
    seconds: float,
    tracker_after: Optional[conv.Pose2D] = None,
    speed: float = 0.5,
    until_handover: bool = False,
):
    """Drive from ``START`` along +x; the tracker takes each hand-over, carried by odometry.

    Returns the hand-overs (each with the true pose then), and the last time,
    odometry and true pose.
    """
    handovers = []
    tracker = tracker_after or conv.Pose2D(0.0, 0.0, 0.0)
    prev_odom = conv.Pose2D(0.0, 0.0, 0.0)
    t, odom, truth = 0.0, prev_odom, START
    for k in range(int(seconds * 15)):
        t = k / 15.0
        truth = conv.Pose2D(START.x + speed * t, START.y, START.theta)
        odom = conv.Pose2D(speed * t, 0.0, 0.0)
        tracker = conv.compose_poses(
            tracker, conv.compose_poses(conv.invert_pose(prev_odom), odom)
        )
        prev_odom = odom
        out = filt.step(t, odom, _scan(truth, boxes), tracker)
        if out is not None:
            handovers.append((out, truth))
            tracker = out.pose
            if until_handover:
                break
    return handovers, (t, odom, truth)


def _filter(boxes: List[Box], **kw) -> LostFilter:
    occ = _occupancy(boxes)
    kw.setdefault("has_pose", False)
    return LostFilter(occ, field=distance_field(occ, 2.0), **kw)


def test_finds_a_robot_with_no_pose_once_it_has_driven_and_confirms_it():
    filt = _filter(FEATURES)
    assert filt.phase == FINDING
    handovers, _ = _drive(filt, FEATURES, seconds=23.0)
    assert len(handovers) == 1
    out, truth = handovers[0]
    assert math.hypot(out.pose.x - truth.x, out.pose.y - truth.y) < 0.3
    assert abs(conv.normalize_angle(out.pose.theta - truth.theta)) < math.radians(10)
    # Provisional for 2 m, then confirmed.
    assert filt.phase == WATCHING
    assert filt.handovers == 1 and filt.withdrawn == 0
    assert any("confirmed" in line for line in filt.log)


def test_does_not_hand_over_in_a_room_that_looks_the_same_both_ways():
    filt = _filter([])
    handovers, _ = _drive(filt, [], seconds=20.0)
    assert handovers == []
    assert filt.phase == FINDING


def test_a_hand_over_the_scans_stop_fitting_is_withdrawn():
    filt = _filter(FEATURES)
    handovers, (t, odom, truth) = _drive(
        filt, FEATURES, seconds=23.0, until_handover=True
    )
    assert len(handovers) == 1 and filt.phase == CONFIRMING
    # The tracker is somewhere else now (say, a bad match pulled it 2 m off)
    # and the robot has stopped: the scans stop fitting before the hand-over
    # is confirmed.
    out = handovers[0][0]
    wrong = conv.Pose2D(out.pose.x - 2.0, out.pose.y + 1.0, out.pose.theta + 0.5)
    for k in range(1, 60):
        filt.step(t + k / 15.0, odom, _scan(truth, FEATURES), wrong)
    assert filt.withdrawn == 1
    # The tracker keeps its pose; the search runs as a background check.
    assert filt.phase == CHECKING
    assert any("checking in the background" in line for line in filt.log)


def test_a_withdrawn_hand_over_is_replaced_once_the_check_finds_a_better_fit():
    filt = _filter(FEATURES)
    handovers, (t, odom, truth) = _drive(
        filt, FEATURES, seconds=23.0, until_handover=True
    )
    out = handovers[0][0]
    wrong = conv.Pose2D(out.pose.x - 2.0, out.pose.y + 1.0, out.pose.theta + 0.5)
    for k in range(1, 60):
        filt.step(t + k / 15.0, odom, _scan(truth, FEATURES), wrong)
    assert filt.phase == CHECKING
    # Driving on down the room and back, the check settles on the true place,
    # which fits far better than the wrong tracker: it moves the tracker there.
    t0 = t + 4.0
    start = truth
    moved = None
    for k in range(1, 80 * 15):
        here = _back_and_forth(start, k / 15.0)
        # Odometry carries on from where it was, along the true motion.
        o = conv.compose_poses(odom, conv.compose_poses(conv.invert_pose(start), here))
        got = filt.step(t0 + k / 15.0, o, _scan(here, FEATURES), wrong)
        if got is not None:
            moved = (got, here)
            break
    assert moved is not None
    got, here = moved
    assert math.hypot(got.pose.x - here.x, got.pose.y - here.y) < 0.3


def _back_and_forth(start: conv.Pose2D, t: float) -> conv.Pose2D:
    """Down the room at 0.5 m/s, turn around in 2 s at each end, and back."""
    lo, hi, speed, turn_s = -5.0, 6.0, 0.5, 2.0
    x, heading = start.x, 0.0
    left = t
    while True:
        end = hi if heading == 0.0 else lo
        leg = abs(end - x) / speed
        if left <= leg:
            step = speed * left * (1.0 if heading == 0.0 else -1.0)
            return conv.Pose2D(x + step, start.y, heading)
        left -= leg
        x = end
        if left <= turn_s:
            return conv.Pose2D(x, start.y, heading + math.pi * left / turn_s)
        left -= turn_s
        heading = math.pi if heading == 0.0 else 0.0


def test_a_scan_the_map_cannot_judge_is_no_evidence_of_a_bad_fit():
    filt = _filter(FEATURES, has_pose=True)
    # Every return lands outside the mapped room.
    far = conv.LaserScan2D(np.full(360, 20.0), -math.pi, 2 * math.pi / 360, 0.05, 25.0)
    outside = conv.Pose2D(30.0, 30.0, 0.0)
    assert filt._fit_is_bad(10.0, far, outside) is None  # noqa: SLF001
    # A scan that does land on the map, at a wrong pose, is still a bad fit.
    assert filt._fit_is_bad(20.0, _scan(START, FEATURES), conv.Pose2D(2.0, -1.0, 1.0))  # noqa: SLF001


def test_watching_a_tracker_that_fits_does_nothing_and_a_wrong_one_starts_a_check():
    filt = _filter(FEATURES, has_pose=True)
    handovers, (t, odom, truth) = _drive(
        filt, FEATURES, seconds=6.0, tracker_after=START
    )
    assert handovers == [] and filt.phase == WATCHING
    wrong = conv.Pose2D(2.0, -1.0, 1.0)
    for k in range(1, 10 * 15):
        filt.step(t + k / 15.0, odom, _scan(truth, FEATURES), wrong)
    assert filt.phase == CHECKING


def test_the_camera_can_hold_back_a_hand_over_and_point_the_search():
    asked = []

    def camera(pose, now):
        asked.append(pose)
        return "camera backs another place", [conv.Pose2D(0.0, 0.0, 0.0)]

    filt = _filter(FEATURES, camera=camera)
    handovers, _ = _drive(filt, FEATURES, seconds=23.0)
    assert handovers == []
    assert asked and filt.phase == FINDING
    assert any("held back" in line for line in filt.log)


def test_distance_field_is_exact_near_walls_and_capped_beyond():
    occ = _occupancy([])
    field = distance_field(occ, 2.0)
    r, c = int((0.0 - occ.origin_y) / RES), int((ROOM[0] + 0.3 - occ.origin_x) / RES)
    # About 0.3 m from the left wall (cell centers, so within a cell).
    assert abs(float(field[r, c]) - 0.3) < 0.06
    r0 = int((0.0 - occ.origin_y) / RES)
    c0 = int((0.0 - occ.origin_x) / RES)
    assert float(field[r0, c0]) == 2.0  # the middle is far from every wall


def _checking_with_a_better_place(filt: LostFilter, t: float, elsewhere: conv.Pose2D):
    """A background check that settles at ``elsewhere``, which fits the recent scans at 0.95."""
    real_fit = filt._recent_fit  # noqa: SLF001
    filt._recent_fit = lambda pose, o: 0.95 if pose is elsewhere else real_fit(pose, o)  # noqa: SLF001
    filt._settled = lambda scan, o, moved: elsewhere  # noqa: SLF001
    filt.phase = CHECKING
    filt._check_started = t  # noqa: SLF001


def test_a_check_does_not_move_a_tracker_that_still_fits():
    # A room whose furniture moved can look more like another place on the
    # old map than like itself. A tracker that explains the recent scans is
    # kept, however well that other place fits.
    filt = _filter(FEATURES, has_pose=True)
    _h, (t, odom, truth) = _drive(filt, FEATURES, seconds=6.0, tracker_after=START)
    elsewhere = conv.Pose2D(4.0, -1.0, 0.0)
    _checking_with_a_better_place(filt, t, elsewhere)
    out = filt.step(t + 0.1, odom, _scan(truth, FEATURES), truth)
    assert out is None
    assert filt.phase == WATCHING
    assert any("tracker fits the recent scans" in line for line in filt.log)


def test_a_check_still_moves_a_tracker_that_does_not_fit():
    filt = _filter(FEATURES, has_pose=True)
    _h, (t, odom, truth) = _drive(filt, FEATURES, seconds=6.0, tracker_after=START)
    elsewhere = conv.Pose2D(truth.x, truth.y, truth.theta)
    wrong = conv.Pose2D(truth.x + 2.0, truth.y - 1.0, truth.theta + 1.0)
    _checking_with_a_better_place(filt, t, elsewhere)
    out = filt.step(t + 0.1, odom, _scan(truth, FEATURES), wrong)
    assert out is not None and out.pose is elsewhere
    assert any("moved the tracker" in line for line in filt.log)


def test_a_check_does_not_move_the_tracker_past_where_the_robot_can_be():
    # Odometry since the last good fit says the robot is within 1 m of the
    # tracker: a place 2.2 m away is not where it is, however well it fits.
    filt = _filter(FEATURES, has_pose=True)
    _h, (t, odom, truth) = _drive(filt, FEATURES, seconds=6.0, tracker_after=START)
    elsewhere = conv.Pose2D(truth.x + 2.0, truth.y - 1.0, truth.theta)
    wrong = conv.Pose2D(truth.x, truth.y, truth.theta + 1.0)
    _checking_with_a_better_place(filt, t, elsewhere)
    out = filt.step(t + 0.1, odom, _scan(truth, FEATURES), wrong, reach=1.0)
    assert out is None
    assert filt.phase == WATCHING
    assert any("the robot is within 1.0 m" in line for line in filt.log)


def _check_settles(filt, health):
    """Watch a tracker 2 m off until a background check starts, then drive on
    down the room and back; what the check does with ``health``."""
    _handovers, (t, odom, truth) = _drive(
        filt, FEATURES, seconds=6.0, tracker_after=START
    )
    wrong = conv.Pose2D(truth.x - 2.0, truth.y + 1.0, truth.theta + 0.5)
    for k in range(1, 10 * 15):
        filt.step(t + k / 15.0, odom, _scan(truth, FEATURES), wrong, None, health)
    assert filt.phase == CHECKING
    t0, start = t + 10.0, truth
    for k in range(1, 80 * 15):
        here = _back_and_forth(start, k / 15.0)
        o = conv.compose_poses(odom, conv.compose_poses(conv.invert_pose(start), here))
        got = filt.step(t0 + k / 15.0, o, _scan(here, FEATURES), wrong, None, health)
        if got is not None or filt.phase != CHECKING:
            return got, here
    return None, None


def test_a_check_keeps_a_tracker_whose_own_fits_hold():
    filt = _filter(FEATURES, has_pose=True)
    got, _here = _check_settles(filt, health=0.9)
    assert got is None and filt.phase == WATCHING
    assert any("own fits hold" in line for line in filt.log)


def test_a_check_moves_a_tracker_whose_own_fits_fail():
    filt = _filter(FEATURES, has_pose=True)
    got, here = _check_settles(filt, health=0.0)
    assert got is not None
    assert math.hypot(got.pose.x - here.x, got.pose.y - here.y) < 0.3


def test_kld_sampling_needs_are_what_the_per_bin_formula_gave():
    # sha256 of [particles needed with k bins occupied] for every k, from the
    # per-call formula this table replaced (nav-stack 1.7.0): a resample used
    # to evaluate it once per particle drawn.
    want = {
        (1000, 20000, 0.05, 0.99): (
            "6669417616da45f14b9c8b072d581ebd41d71f6bfbd63df00252fe4dc35f497f"
        ),
        (200, 3000, 0.1, 0.95): (
            "bbb6a3704d2365543908f32eb6a6edd1b48bce270b6e6618473825989442e547"
        ),
    }
    for settings, digest in want.items():
        need = _kld_needs(*settings)
        assert hashlib.sha256(need.tobytes()).hexdigest() == digest
        assert need[0] == need[1] == settings[0]
        assert (np.diff(need) >= 0).all() and need[-1] <= settings[1]
