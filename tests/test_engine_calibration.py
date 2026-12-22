"""The engine's use of a learned scan delay and odometry scale (localizing, fine_match)."""

from __future__ import annotations

import math

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin import calibration as sensor_cal
from src.slam_builtin.engine import MODE_LOCALIZING, BuiltinSlamEngine


class _Sensors:
    def __init__(self) -> None:
        self.captured_at = float("nan")

    def get_scan(self, max_age_s: float = 2.0):
        return None

    def get_odom(self):
        return None

    def scan_captured_at(self) -> float:
        return self.captured_at


LEARNED = sensor_cal.Calibration(
    delay_s=0.08,
    turn_scale=0.98,
    dist_scale=0.99,
    turn_seen_deg=1000.0,
    pairs=500,
    confident=True,
)


def _engine(tmp_path, **extra):
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidar": "front",
            "maps_dir": str(tmp_path),
            "mode": "localizing",
            **extra,
        }
    )
    sensors = _Sensors()
    engine = BuiltinSlamEngine(cfg, sensors, MapStore(str(tmp_path)), rate_hz=5.0)  # type: ignore[arg-type]
    engine._mode = MODE_LOCALIZING  # noqa: SLF001
    return engine, sensors


def test_odometry_is_scaled_by_what_was_learned(tmp_path):
    engine, _ = _engine(tmp_path, fine_match=True)
    engine._cal = LEARNED  # noqa: SLF001
    before = conv.Pose2D(1.0, 2.0, 0.3)
    raw = conv.compose_poses(before, conv.Pose2D(0.5, 0.0, math.radians(9.8)))
    out = engine._correct_odometry(before, raw, now=10.0)  # noqa: SLF001
    step = conv.compose_poses(conv.invert_pose(before), out)
    assert abs(step.theta - math.radians(9.8) / 0.98) < 1e-9
    assert abs(step.x - 0.5 / 0.99) < 1e-9
    # The learner keeps seeing the raw step.
    assert abs(engine._raw_chain.theta - math.radians(9.8)) < 1e-9  # noqa: SLF001


def test_without_fine_match_odometry_and_scan_times_are_untouched(tmp_path):
    engine, sensors = _engine(tmp_path, fine_match=False)
    engine._cal = LEARNED  # noqa: SLF001
    before = conv.Pose2D(0.0, 0.0, 0.0)
    raw = conv.Pose2D(0.5, 0.0, 0.2)
    assert engine._correct_odometry(before, raw, now=1.0) == raw  # noqa: SLF001
    assert engine.diagnostics()["sensor_calibration"]["enabled"] is False


def test_the_scan_is_placed_at_its_learned_capture_time(tmp_path):
    engine, sensors = _engine(tmp_path, fine_match=True)
    # Odometry history: the robot turned 0.1 rad per 0.1 s up to t = 2.0.
    for k in range(21):
        t = 0.1 * k
        engine._odom_hist.append((t, conv.Pose2D(0.0, 0.0, 1.0 * t)))  # noqa: SLF001
    sensors.captured_at = 1.9
    without = engine._scan_capture_motion()  # noqa: SLF001
    engine._cal = LEARNED  # noqa: SLF001
    with_delay = engine._scan_capture_motion()  # noqa: SLF001
    # Stamped 0.1 s before the newest odometry; taken 0.08 s before that.
    assert abs(without.theta - 0.1) < 1e-9
    assert abs(with_delay.theta - 0.18) < 1e-9


def test_a_calibration_saved_earlier_is_used_from_the_start(tmp_path):
    sensor_cal.save(tmp_path, LEARNED)
    engine, _ = _engine(tmp_path, fine_match=True)
    engine._load_calibration_once()  # noqa: SLF001
    assert engine._cal == LEARNED  # noqa: SLF001
    status = engine.diagnostics()["sensor_calibration"]
    assert status["enabled"] is True
    assert status["in_use"]["scan_delay_ms"] == 80.0
    assert status["learning"]["confident"] is False


def test_sensor_calibration_off_keeps_learning_out(tmp_path):
    engine, _ = _engine(tmp_path, fine_match=True, sensor_calibration=False)
    engine._cal = LEARNED  # noqa: SLF001
    raw = conv.Pose2D(0.5, 0.0, 0.2)
    assert engine._correct_odometry(conv.Pose2D(0, 0, 0), raw, now=1.0) == raw  # noqa: SLF001
