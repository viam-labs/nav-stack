"""A live obstacle the saved map lacks, sitting on the route, asks for a replan."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.geom.conversions import Pose2D
from src.nav.control import periodic_replan
from src.nav.control.escape import IDLE
from src.nav.control.periodic_replan import _live_route_replan_due
from src.nav.planning.costmap import build_costmap
from src.nav.planning.local_costmap import (
    LocalCostmapView,
    live_obstacle_on_route,
    room_beside_route,
)
from src.nav.types import OccupancyGrid, Path2D

RES = 0.05
RADIUS = 0.42
# the route runs along y = 3 through a 10 m by 6 m room whose only wall is at y = 2
PATH = Path2D(points=((1.0, 3.0), (9.0, 3.0)))
POSE = Pose2D(2.0, 3.0, 0.0)


def _static():
    grid = np.zeros((int(6.0 / RES), int(10.0 / RES)), dtype=np.int16)
    grid[int(2.0 / RES), :] = 100
    occ = OccupancyGrid(grid=grid, resolution=RES, origin_x=0.0, origin_y=0.0)
    costs = build_costmap(occ, inflation_radius_m=RADIUS, robot_radius_m=RADIUS)
    return occ, costs


def _view(hits):
    # a 4 m window centered on the robot, holding only raw live hits
    n = int(4.0 / RES)
    ox, oy = POSE.x - 2.0, POSE.y - 2.0
    raw = np.zeros((n, n), dtype=np.int16)
    for x, y in hits:
        raw[int((y - oy) / RES), int((x - ox) / RES)] = 100
    occ = OccupancyGrid(grid=raw, resolution=RES, origin_x=ox, origin_y=oy)
    return LocalCostmapView(
        costs=np.zeros((n, n), dtype=np.uint8), occ=occ, origin_x=ox, origin_y=oy
    )


def _on_route(hits, ahead_m=2.0):
    occ, costs = _static()
    return live_obstacle_on_route(
        _view(hits), occ, costs, PATH, POSE, ahead_m=ahead_m, radius_m=RADIUS
    )


def test_a_new_obstacle_beside_the_centerline_is_on_the_route():
    # 0.3 m off the centerline: the path misses the hit cell, but the body would not
    x, y, heading = _on_route([(3.0, 3.3)])
    assert abs(y - 3.0) < 1e-9 and 2.6 < x <= 3.0 and heading == 0.0


def test_an_obstacle_clear_of_the_body_is_not():
    assert _on_route([(3.0, 3.6)]) is None


def test_a_mapped_wall_seen_a_little_off_is_not_a_new_obstacle():
    # the wall at y = 2 seen 0.2 m into the room, with the route squeezed up against it
    occ, costs = _static()
    tight = Path2D(points=((1.0, 2.5), (9.0, 2.5)))
    hits = [(x, 2.2) for x in np.arange(2.0, 3.9, RES)]
    assert None is live_obstacle_on_route(
        _view(hits),
        occ,
        costs,
        tight,
        Pose2D(2.0, 2.5, 0.0),
        ahead_m=2.0,
        radius_m=RADIUS,
    )


def test_only_the_route_ahead_counts():
    assert _on_route([(1.2, 3.0)]) is None
    assert _on_route([(3.9, 3.0)], ahead_m=1.0) is None
    assert _on_route([(3.9, 3.0)], ahead_m=2.0)


def test_room_beside_the_route_is_judged_on_the_saved_map():
    occ, costs = _static()
    # open floor above the route, the wall's clearance below it
    assert room_beside_route(occ, costs, 3.0, 3.0, 0.0, reach_m=2 * RADIUS)
    # a second wall at y = 3.4 leaves a hall too narrow to pass anything in
    occ.grid[int(3.4 / RES), :] = 100
    costs = build_costmap(occ, inflation_radius_m=RADIUS, robot_radius_m=RADIUS)
    assert not room_beside_route(occ, costs, 3.0, 2.7, 0.0, reach_m=2 * RADIUS)


def _due(ep, now, hits, untrusted=False, **tick_fields):
    occ, costs = _static()
    nav = SimpleNamespace(_robot_radius=RADIUS, _replan_period=1.0)
    fields = dict(
        local_view=_view(hits),
        map_untrusted=untrusted,
        path=PATH,
        pose=POSE,
        now=now,
        local_blocked=False,
        waiting_for_clear=False,
        loc_hold_motion=False,
        corridor_yaw=None,
        progress={"obstacle": "avoid"},
    )
    fields.update(tick_fields)
    return _live_route_replan_due(nav, ep, SimpleNamespace(**fields), occ, costs)


def _episode():
    return SimpleNamespace(
        live_route_blocked_since=None,
        live_route_replan_fails=0,
        last_live_route_replan_at=0.0,
        corridor_heading=None,
        backup_active=False,
        escape_m=SimpleNamespace(mode=IDLE),
    )


def test_a_replan_waits_for_the_obstacle_to_stay():
    ep = _episode()
    hits = [(3.0, 3.3)]
    assert not _due(ep, 100.0, hits)
    assert _due(ep, 101.0, hits)
    # someone who walked through leaves no claim behind
    assert not _due(ep, 102.0, [])
    assert not _due(ep, 103.0, hits)


def test_failed_replans_back_off_and_then_stop_until_the_route_clears():
    ep = _episode()
    hits = [(3.0, 3.3)]
    _due(ep, 100.0, hits)
    asked = []
    for now in np.arange(101.0, 131.0, 1.0):
        if _due(ep, float(now), hits):
            asked.append(float(now))
            ep.last_live_route_replan_at = float(now)
            ep.live_route_replan_fails += 1
    assert asked == [101.0, 103.0, 107.0]
    assert len(asked) == periodic_replan.LIVE_ROUTE_REPLAN_TRIES
    _due(ep, 131.0, [])
    _due(ep, 132.0, hits)
    assert _due(ep, 133.0, hits)


def test_no_replan_on_a_map_we_do_not_trust():
    ep = _episode()
    hits = [(3.0, 3.3)]
    assert not _due(ep, 100.0, hits, untrusted=True)
    assert not _due(ep, 101.0, hits, untrusted=True)


def test_no_replan_while_blocked_or_partway_through_a_recovery():
    hits = [(3.0, 3.3)]
    for held in (
        {"local_blocked": True},
        {"waiting_for_clear": True},
        {"corridor_yaw": 0.3},
        {"progress": {"obstacle": "narrow_reverse"}},
    ):
        ep = _episode()
        _due(ep, 100.0, hits)
        assert not _due(ep, 101.0, hits, **held)
        # the obstacle is still there, so the robot asks as soon as it drives normally again
        assert _due(ep, 101.1, hits)
    ep = _episode()
    ep.backup_active = True
    _due(ep, 100.0, hits)
    assert not _due(ep, 101.0, hits)
