"""The fine fit: the last few centimeters of a scan match, on the walls' distance field."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from src.geom import conversions as conv
from src.nav.localize.global_localize import OccupancyMap
from src.slam_builtin import scan_match

Box = Tuple[float, float, float, float]  # x0, y0, x1, y1

RES = 0.05


def _occupancy(room: Box, boxes: List[Box]) -> OccupancyMap:
    """Wall cells hold the room's outline and the boxes, the rest is free."""
    x0, y0, x1, y1 = room
    ox, oy = x0 - 1.0, y0 - 1.0
    w = int(round((x1 - x0 + 2.0) / RES))
    h = int(round((y1 - y0 + 2.0) / RES))
    xs = ox + (np.arange(w) + 0.5) * RES
    ys = oy + (np.arange(h) + 0.5) * RES
    gx, gy = np.meshgrid(xs, ys)
    grid = np.full((h, w), -1, dtype=np.int16)
    near = RES / 2 + 1e-9
    inside = (gx > x0 - near) & (gx < x1 + near) & (gy > y0 - near) & (gy < y1 + near)
    grid[inside] = 0
    walls = inside & (
        (np.abs(gx - x0) < near)
        | (np.abs(gx - x1) < near)
        | (np.abs(gy - y0) < near)
        | (np.abs(gy - y1) < near)
    )
    for bx0, by0, bx1, by1 in boxes:
        walls |= (
            (gx >= bx0 - near)
            & (gx <= bx1 + near)
            & ((np.abs(gy - by0) < near) | (np.abs(gy - by1) < near))
        )
        walls |= (
            (gy >= by0 - near)
            & (gy <= by1 + near)
            & ((np.abs(gx - bx0) < near) | (np.abs(gx - bx1) < near))
        )
    grid[walls] = 100
    return OccupancyMap(grid=grid, resolution=RES, origin_x=ox, origin_y=oy)


def _ray_box(px, py, dx, dy, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    with np.errstate(divide="ignore", invalid="ignore"):
        tx0, tx1 = (x0 - px) / dx, (x1 - px) / dx
        ty0, ty1 = (y0 - py) / dy, (y1 - py) / dy
    tmin = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
    tmax = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
    return np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)


def _scan(
    pose: conv.Pose2D, room: Box, boxes: List[Box], max_range: float = 25.0
) -> conv.LaserScan2D:
    angles = -math.pi + np.arange(720) * (2 * math.pi / 720)
    dx, dy = np.cos(angles + pose.theta), np.sin(angles + pose.theta)
    x0, y0, x1, y1 = room
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 0, (x1 - pose.x) / dx, (x0 - pose.x) / dx)
        ty = np.where(dy > 0, (y1 - pose.y) / dy, (y0 - pose.y) / dy)
    r = np.minimum(
        np.where(np.isfinite(tx), tx, np.inf), np.where(np.isfinite(ty), ty, np.inf)
    )
    for box in boxes:
        r = np.minimum(r, _ray_box(pose.x, pose.y, dx, dy, box))
    r = np.where(r <= max_range, r, np.inf)
    return conv.LaserScan2D(r, -math.pi, 2 * math.pi / 720, 0.05, max_range)


ROOM: Box = (-5.0, -3.0, 5.0, 3.0)
FURNITURE: List[Box] = [(2.0, 1.0, 3.0, 2.0), (-3.5, -2.0, -2.5, -1.2)]
TRUTH = conv.Pose2D(0.31, -0.42, 0.2)


def _off(a: conv.Pose2D, b: conv.Pose2D) -> Tuple[float, float]:
    return (
        math.hypot(a.x - b.x, a.y - b.y),
        abs(math.degrees(conv.normalize_angle(a.theta - b.theta))),
    )


def test_a_few_centimeters_off_is_closed_to_under_one():
    occ = _occupancy(ROOM, FURNITURE)
    field = scan_match.wall_field(occ)
    scan = _scan(TRUTH, ROOM, FURNITURE)
    start = conv.Pose2D(
        TRUTH.x + 0.03, TRUTH.y - 0.025, TRUTH.theta + math.radians(1.0)
    )
    fit = scan_match.fine_fit(occ, field, scan, start)
    assert fit is not None
    dist, deg = _off(fit.pose, TRUTH)
    assert dist < 0.01 and deg < 0.3, (dist, deg)
    assert fit.cost < fit.start_cost


def test_furniture_the_map_does_not_have_does_not_pull():
    # The map was drawn before a cabinet arrived: its returns are far from
    # every wall the map knows and are left out.
    occ = _occupancy(ROOM, FURNITURE)
    field = scan_match.wall_field(occ)
    cabinet: Box = (0.8, 0.4, 1.6, 1.4)
    scan = _scan(TRUTH, ROOM, FURNITURE + [cabinet])
    start = conv.Pose2D(TRUTH.x - 0.02, TRUTH.y + 0.03, TRUTH.theta)
    fit = scan_match.fine_fit(occ, field, scan, start)
    assert fit is not None
    dist, deg = _off(fit.pose, TRUTH)
    assert dist < 0.01 and deg < 0.3, (dist, deg)


def test_along_a_bare_corridor_the_pose_stays_where_it_was():
    # Walls on both sides and no end in range: the walls fix the sideways
    # position and the heading, and nothing fixes the position along the
    # hall, so it stays at the start instead of wandering.
    corridor: Box = (-30.0, -1.0, 30.0, 1.0)
    occ = _occupancy(corridor, [])
    field = scan_match.wall_field(occ)
    truth = conv.Pose2D(0.0, 0.1, 0.0)
    scan = _scan(truth, corridor, [], max_range=8.0)
    start = conv.Pose2D(0.04, 0.14, math.radians(1.0))
    fit = scan_match.fine_fit(occ, field, scan, start)
    assert fit is not None
    assert abs(fit.pose.y - truth.y) < 0.01
    assert abs(math.degrees(fit.pose.theta)) < 0.3
    assert abs(fit.pose.x - start.x) < 0.005


def test_more_than_a_polish_is_refused():
    # A pose 20 cm off is the grid search's to fix; the fit says no rather
    # than walk part-way.
    occ = _occupancy(ROOM, FURNITURE)
    field = scan_match.wall_field(occ)
    scan = _scan(TRUTH, ROOM, FURNITURE)
    start = conv.Pose2D(TRUTH.x + 0.2, TRUTH.y, TRUTH.theta)
    fit = scan_match.fine_fit(occ, field, scan, start)
    assert fit is None or _off(fit.pose, start)[0] <= scan_match.FINE_MAX_SHIFT_M


def test_a_scan_that_lands_on_nothing_is_refused():
    occ = _occupancy(ROOM, FURNITURE)
    field = scan_match.wall_field(occ)
    scan = _scan(TRUTH, ROOM, FURNITURE)
    # The same scan, read 2 m away: almost nothing lands near a wall.
    start = conv.Pose2D(TRUTH.x + 2.0, TRUTH.y + 1.1, TRUTH.theta + 0.7)
    assert scan_match.fine_fit(occ, field, scan, start) is None
