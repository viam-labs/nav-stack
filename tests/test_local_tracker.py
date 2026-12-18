"""The local tracker in localizing mode (fine_match): proposals, drift budget, reach."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import MODE_LOCALIZING, MODE_MAPPING, BuiltinSlamEngine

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


def _wall_info(returns: float = 200.0):
    """A fit's information when ``returns`` pin x, y and heading alike."""
    return np.diag([returns, returns, returns * 4.0])


def test_with_fine_kalman_a_confirmed_pose_is_only_nudged_by_one_fit(tmp_path):
    engine = _engine(tmp_path, fine_match=True, fine_kalman=True)
    here = conv.Pose2D(1.0, 1.0, 0.0)
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(here, seed=True)  # noqa: SLF001
        # Many good fits since: the pose is known to about a centimeter.
        engine._fk_P = np.diag([0.01**2, 0.01**2, math.radians(0.3) ** 2, 0.06**2])  # noqa: SLF001
        pulled = conv.Pose2D(1.08, 1.0, 0.0)
        after = engine._fk_update(here, pulled, _wall_info())  # noqa: SLF001
    assert 0.0 < after.x - here.x < 0.01


def test_with_fine_kalman_a_placed_pose_follows_the_fit(tmp_path):
    engine = _engine(tmp_path, fine_match=True, fine_kalman=True)
    here = conv.Pose2D(1.0, 1.0, 0.0)
    engine.set_pose(here)
    with engine._lock:  # noqa: SLF001
        after = engine._fk_update(here, conv.Pose2D(1.08, 1.0, 0.0), _wall_info())  # noqa: SLF001
    assert after.x - here.x > 0.07


def test_with_fine_kalman_driving_makes_the_pose_less_sure(tmp_path):
    engine = _engine(tmp_path, fine_match=True, fine_kalman=True)
    start = conv.Pose2D(0.0, 0.0, 0.0)
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(start, seed=True)  # noqa: SLF001
        engine._fk_P = np.diag([0.01**2, 0.01**2, math.radians(0.3) ** 2, 0.06**2])  # noqa: SLF001
        before = np.trace(engine._fk_P[:2, :2])  # noqa: SLF001
        pose = start
        for _ in range(20):  # 4 m, a quarter turn
            nxt = conv.compose_poses(pose, conv.Pose2D(0.2, 0.0, math.radians(4.5)))
            engine._fk_predict(pose, nxt)  # noqa: SLF001
            pose = nxt
        after = np.trace(engine._fk_P[:2, :2])  # noqa: SLF001
    assert after > 4.0 * before


def test_with_fine_kalman_a_far_jump_is_refused_until_the_pose_is_unsure(tmp_path):
    engine = _engine(tmp_path, fine_match=True, fine_kalman=True)
    here = conv.Pose2D(1.0, 1.0, 0.0)
    far = conv.Pose2D(1.4, 1.0, math.radians(-5.0))
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(here, seed=True)  # noqa: SLF001
        assert not engine._fk_beyond_gate(here, far)  # noqa: SLF001
        engine._fk_P = np.diag([0.02**2, 0.02**2, math.radians(1.0) ** 2, 0.06**2])  # noqa: SLF001
        assert engine._fk_beyond_gate(here, far)  # noqa: SLF001
    off = _engine(tmp_path, fine_match=True, fine_kalman=False)
    with off._lock:  # noqa: SLF001
        off._anchor_locked(here, seed=True)  # noqa: SLF001
        off._fk_P = np.diag([0.02**2, 0.02**2, math.radians(1.0) ** 2, 0.06**2])  # noqa: SLF001
        assert not off._fk_beyond_gate(here, far)  # noqa: SLF001


def test_with_fine_kalman_wheels_that_over_read_are_learned_as_scale(tmp_path):
    # Odometry says 10 cm a step, the robot drives 9: the fits keep pulling
    # it back along the way, and that pull is learned as scale.
    engine = _engine(tmp_path, fine_match=True, fine_kalman=True)
    truth = conv.Pose2D(0.0, 0.0, 0.3)
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(truth, seed=True)  # noqa: SLF001
        pose = truth
        for _ in range(60):  # 6 m by odometry
            odo = conv.compose_poses(pose, conv.Pose2D(0.10, 0.0, 0.0))
            pose = engine._fk_predict(pose, odo)  # noqa: SLF001
            truth = conv.compose_poses(truth, conv.Pose2D(0.09, 0.0, 0.0))
            pose = engine._fk_update(pose, truth, _wall_info())  # noqa: SLF001
        assert abs(engine._fk_scale - 0.9) < 0.02  # noqa: SLF001
        assert _off(pose, truth) < 0.02
        # A placed pose starts over on the pose, not on the wheels.
        engine._anchor_locked(conv.Pose2D(5.0, 5.0, 0.0), seed=True)  # noqa: SLF001
        assert abs(engine._fk_scale - 0.9) < 0.02  # noqa: SLF001


def test_the_tracker_reports_how_many_of_its_recent_fits_held(tmp_path):
    engine = _engine(tmp_path, fine_match=True)
    engine.set_pose(conv.Pose2D(0.0, 0.0, 0.0))
    assert engine.tracker_fit_health() is None  # nothing to judge yet
    now = time.monotonic()
    with engine._lock:  # noqa: SLF001
        for k in range(12):
            engine._fit_history.append((now - 0.3 * k, k % 4 != 0))  # noqa: SLF001
        # Older than the window: not counted.
        engine._fit_history.appendleft((now - 30.0, False))  # noqa: SLF001
    assert engine.tracker_fit_health() == pytest.approx(9 / 12)
    # A placed pose starts over.
    engine.set_pose(conv.Pose2D(3.0, 0.0, 0.0))
    assert engine.tracker_fit_health() is None
    off = _engine(tmp_path, fine_match=False)
    assert off.tracker_fit_health() is None


def _turn_in_place_sigmas(engine) -> tuple:
    start = conv.Pose2D(0.0, 0.0, 0.0)
    with engine._lock:  # noqa: SLF001
        engine._anchor_locked(start, seed=True)  # noqa: SLF001
        engine._fk_P = np.diag([0.01**2, 0.01**2, math.radians(0.3) ** 2, 0.01**2])  # noqa: SLF001
        before = start
        for k in range(1, 19):  # 90 degrees in 5 degree steps
            after = conv.Pose2D(0.0, 0.0, math.radians(5.0 * k))
            engine._fk_predict(before, after)  # noqa: SLF001
            before = after
        P = engine._fk_P  # noqa: SLF001
    return math.sqrt(max(P[0, 0], P[1, 1])), math.degrees(math.sqrt(P[2, 2]))


def test_a_trusted_movement_sensor_pose_stays_sure_through_a_turn_in_place(tmp_path):
    wheels = _engine(tmp_path, fine_match=True, fine_kalman=True)
    lio = _engine(
        tmp_path, fine_match=True, fine_kalman=True, movement_sensor_pose=True
    )
    wheels_m, wheels_deg = _turn_in_place_sigmas(wheels)
    lio_m, lio_deg = _turn_in_place_sigmas(lio)
    # Wheels skid turning in place: the pose is left over half a meter unsure,
    # so the next scan fits are taken nearly whole.
    assert wheels_m > 0.5
    # The lidar-inertial odometry does not, and its heading stays surer too.
    assert lio_m < 0.02
    assert lio_deg < 0.35 < wheels_deg


def _predict_sway(engine) -> float:
    """Heading after a 30-degree odometry step between two reads. The test
    engine ticks at 5 Hz, where wheels allow 24 degrees a tick."""
    engine._pose = conv.Pose2D(0.0, 0.0, 0.0)  # noqa: SLF001
    first = conv.OdomReading(0.0, 0.0, 0.0, pose=conv.Pose2D(2.0, 1.0, 0.5))
    engine._predict(first, 100.0)  # noqa: SLF001
    swayed = conv.OdomReading(
        0.0, 0.0, 0.0, pose=conv.Pose2D(2.0, 1.0, 0.5 + math.radians(30.0))
    )
    return math.degrees(engine._predict(swayed, 100.05).theta)  # noqa: SLF001


def test_a_trusted_movement_sensor_pose_keeps_a_fast_sway_step(tmp_path):
    wheels = _engine(tmp_path, fine_match=True)
    lio = _engine(tmp_path, fine_match=True, movement_sensor_pose=True)
    # Wheels and a compass: a step the body cannot turn is a snap, refused.
    assert abs(_predict_sway(wheels)) < 0.1
    # Lidar-inertial odometry: the body did turn.
    assert abs(_predict_sway(lio) - 30.0) < 0.1


def _mapping_pull(engine) -> float:
    """How far one well-scored scan match 5 cm and 2 degrees off moves a
    mapping pose."""
    engine._mode = MODE_MAPPING  # noqa: SLF001
    predicted = conv.Pose2D(1.0, 2.0, 0.3)
    matched = conv.Pose2D(1.05, 2.0, 0.3 + math.radians(2.0))
    engine._pose = predicted  # noqa: SLF001
    engine._last_prior_score = 0.9  # noqa: SLF001
    engine._apply_match(predicted, matched, None)  # noqa: SLF001
    return _off(engine.get_pose(), predicted)


def test_mapping_on_a_trusted_movement_sensor_pose_is_not_pulled_by_matches(tmp_path):
    """The map is drawn from the poses; a match against it compares them with
    themselves. On two X2 walks the pulls walked the pose 1.8-2.8 m in all,
    and the scans painted there fit their own map 67-75% of the time against
    82-85% on the odometry alone."""
    wheels = _engine(tmp_path)
    lio = _engine(tmp_path, movement_sensor_pose=True)
    # Wheels slip: a mapping pose follows its matches.
    assert _mapping_pull(wheels) > 0.02
    # A lidar-inertial odometry is the map's pose.
    assert _mapping_pull(lio) == 0.0
    # Localizing on it still takes fits, weighed (see above).
    assert lio._mapping_on_trusted_pose() is True  # noqa: SLF001
    lio._mode = MODE_LOCALIZING  # noqa: SLF001
    assert lio._mapping_on_trusted_pose() is False  # noqa: SLF001
