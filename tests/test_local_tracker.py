"""The local tracker in localizing mode (fine_match): proposals, drift budget, reach."""

from __future__ import annotations

import math
import time

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import MODE_LOCALIZING, BuiltinSlamEngine

from .test_fine_fit import FURNITURE, ROOM, _occupancy, _scan

TRUTH = conv.Pose2D(0.31, -0.42, 0.2)


class _Sensors:
    def get_scan(self, max_age_s: float = 2.0):
        return None

    def get_odom(self):
        return None


def _engine(tmp_path, **extra) -> BuiltinSlamEngine:
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidar": "front",
            "maps_dir": str(tmp_path),
            "mode": "localizing",
            **extra,
        }
    )
    engine = BuiltinSlamEngine(cfg, _Sensors(), MapStore(str(tmp_path)), rate_hz=5.0)  # type: ignore[arg-type]
    engine._mode = MODE_LOCALIZING  # noqa: SLF001
    engine._FINE_FIELD_INLINE = True  # noqa: SLF001
    return engine


def _off(a: conv.Pose2D, b: conv.Pose2D) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def test_a_wrong_grid_proposal_loses_to_the_fit_from_the_prediction(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    occ = _occupancy(ROOM, FURNITURE)
    scan = _scan(TRUTH, ROOM, FURNITURE)
    predicted = conv.Pose2D(TRUTH.x + 0.03, TRUTH.y - 0.02, TRUTH.theta)
    wrong = conv.Pose2D(TRUTH.x + 0.40, TRUTH.y + 0.10, TRUTH.theta + 0.05)
    pose, *_rest = engine._fine_polish(occ, (wrong, 0.5, 0.4, -1.0, scan), predicted)  # noqa: SLF001
    assert _off(pose, TRUTH) < 0.01
    assert engine._fine_from_prior and not engine._fine_vetted  # noqa: SLF001


def test_a_right_grid_proposal_is_taken_when_the_prediction_is_far_off(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    occ = _occupancy(ROOM, FURNITURE)
    scan = _scan(TRUTH, ROOM, FURNITURE)
    # Odometry slipped 30 cm: past what a fit from there closes.
    predicted = conv.Pose2D(TRUTH.x - 0.30, TRUTH.y, TRUTH.theta)
    near = conv.Pose2D(TRUTH.x + 0.02, TRUTH.y + 0.01, TRUTH.theta)
    pose, *_rest = engine._fine_polish(occ, (near, 0.8, 0.2, -1.0, scan), predicted)  # noqa: SLF001
    assert _off(pose, TRUTH) < 0.01
    assert engine._fine_vetted  # noqa: SLF001


def test_a_correction_cannot_place_the_pose_farther_than_odometry_drifts(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(conv.Pose2D(1.0, 1.0, 0.0), seed=False)  # noqa: SLF001
    # Driven 2 m straight since the reference: radius 20 cm + 3% x 2 m.
    engine._odom_chain = conv.Pose2D(2.0, 0.0, 0.0)  # noqa: SLF001
    engine._ref_path = 2.0  # noqa: SLF001
    carried = conv.Pose2D(3.0, 1.0, 0.0)
    near = conv.Pose2D(3.1, 1.05, 0.0)
    far = conv.Pose2D(3.7, 1.0, 0.0)
    assert not engine._outside_drift(near)  # noqa: SLF001
    assert engine._outside_drift(far)  # noqa: SLF001
    clipped = engine._within_drift(far)  # noqa: SLF001
    assert abs(_off(clipped, carried) - 0.26) < 1e-6
    assert engine._within_drift(near) == near  # noqa: SLF001


def test_a_placed_pose_restarts_the_budget_with_room_to_settle(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    engine.set_pose(conv.Pose2D(5.0, 2.0, 1.0))
    r_xy, _r_yaw = engine._drift_radius()  # noqa: SLF001
    assert r_xy == engine._DRIFT_SEED_M  # noqa: SLF001


def test_a_placed_pose_s_heading_doubt_widens_the_budget_as_the_robot_drives(tmp_path):
    # A pose placed 12 degrees off and corrected by the fit: the reference left
    # behind walks sideways as it is carried along, and the right pose must
    # stay inside the radius.
    engine = _engine(tmp_path, fine_match=True)
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(conv.Pose2D(0.0, 0.0, math.radians(-12.0)), seed=True)  # noqa: SLF001
    engine._odom_chain = conv.Pose2D(4.0, 0.0, 0.0)  # noqa: SLF001
    engine._ref_path = 4.0  # noqa: SLF001
    # Carried 4 m, the reference sits 83 cm to the side of the truth.
    truth = conv.Pose2D(4.0, 0.0, 0.0)
    assert not engine._outside_drift(truth)  # noqa: SLF001
    assert engine._within_drift(truth) == truth  # noqa: SLF001
    # Once the map confirms a pose, its heading is known and it does not widen.
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(conv.Pose2D(0.0, 0.0, 0.0), seed=False)  # noqa: SLF001
    engine._ref_path = 4.0  # noqa: SLF001
    r_xy, _r_yaw = engine._drift_radius()  # noqa: SLF001
    assert abs(r_xy - (engine._DRIFT_ANCHOR_M + 4.0 * engine._DRIFT_PER_M)) < 1e-9  # noqa: SLF001


def test_the_lost_filter_is_told_how_far_the_robot_can_be(tmp_path):
    off = _engine(tmp_path, fine_match=False)
    off.set_pose(conv.Pose2D(0.0, 0.0, 0.0))
    assert off.pose_reach_m() is None
    on = _engine(tmp_path, fine_match=True)
    with on._lock:  # noqa: SLF001
        on._anchor_locked(conv.Pose2D(0.0, 0.0, 0.0), seed=False)  # noqa: SLF001
    reach = on.pose_reach_m()
    assert reach is not None and 0.3 < reach < 1.0


def test_a_large_correction_is_confirmed_along_odometry(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    first = conv.Pose2D(2.0, 0.5, 0.0)
    engine._pending_match = first  # noqa: SLF001
    engine._pending_from = conv.Pose2D(1.6, 0.5, 0.0)  # noqa: SLF001
    # The robot drove 0.4 m since: the first match, carried along, is where
    # the second one should be.
    carried = engine._pending_carried(conv.Pose2D(2.0, 0.5, 0.0))  # noqa: SLF001
    assert abs(carried.x - 2.4) < 1e-9 and abs(carried.y - 0.5) < 1e-9
    off = _engine(tmp_path, fine_match=False)
    off._pending_match = first  # noqa: SLF001
    off._pending_from = conv.Pose2D(1.6, 0.5, 0.0)  # noqa: SLF001
    assert off._pending_carried(conv.Pose2D(2.0, 0.5, 0.0)) == first  # noqa: SLF001


def test_on_a_robot_the_wall_field_is_built_beside_the_update_loop(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    engine._FINE_FIELD_INLINE = False  # noqa: SLF001
    occ = _occupancy(ROOM, FURNITURE)
    scan = _scan(TRUTH, ROOM, FURNITURE)
    predicted = conv.Pose2D(TRUTH.x + 0.03, TRUTH.y, TRUTH.theta)
    found = (None, 0.5, 0.4, -1.0, scan)
    # Not ready yet: this match goes on without the fit.
    assert engine._fine_polish(occ, found, predicted) is found  # noqa: SLF001
    for _ in range(200):
        if engine._fine_field_map is occ:  # noqa: SLF001
            break
        time.sleep(0.01)
    pose, *_rest = engine._fine_polish(occ, found, predicted)  # noqa: SLF001
    assert _off(pose, TRUTH) < 0.01


def test_a_placed_pose_gives_no_reach_until_the_map_confirms_it(tmp_path):
    # A lost-filter hand-over can be to the wrong place; nothing may be held
    # to it until good fits confirm it.
    engine = _engine(tmp_path, fine_match=True)
    engine.set_pose(conv.Pose2D(5.0, 2.0, 1.0))
    assert engine.pose_reach_m() is None
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(conv.Pose2D(5.0, 2.0, 1.0), seed=False)  # noqa: SLF001
    assert engine.pose_reach_m() is not None
