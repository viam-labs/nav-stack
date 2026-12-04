"""Mapping: a robot standing still repaints a view it has painted only rarely."""

from __future__ import annotations

import math

import numpy as np

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import BuiltinSlamEngine


class _Sensors:
    def get_scan(self, max_age_s: float = 2.0):
        return None

    def get_odom(self):
        return None


def _engine(tmp_path) -> BuiltinSlamEngine:
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    return BuiltinSlamEngine(cfg, _Sensors(), MapStore(str(tmp_path)), rate_hz=5.0)  # type: ignore[arg-type]


def _room_scan(half: float = 3.0) -> conv.LaserScan2D:
    """From the middle of a square room, ``2 * half`` meters across."""
    bins = 720
    inc = 2.0 * math.pi / bins
    ang = -math.pi + (np.arange(bins) + 0.5) * inc
    ranges = np.minimum(
        half / np.maximum(np.abs(np.cos(ang)), 1e-9),
        half / np.maximum(np.abs(np.sin(ang)), 1e-9),
    )
    return conv.LaserScan2D(ranges, -math.pi, inc, 0.05, 25.0)


def test_a_parked_robot_repaints_its_view_every_half_minute(tmp_path):
    engine = _engine(tmp_path)
    scan = _room_scan()
    engine._maybe_insert_scan(scan, 0.0)  # noqa: SLF001
    assert engine._updates == 1  # noqa: SLF001
    for t in range(1, 30):
        engine._maybe_insert_scan(scan, float(t))  # noqa: SLF001
    assert engine._updates == 1  # noqa: SLF001
    engine._maybe_insert_scan(scan, engine._PARKED_REPAINT_S)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001


def test_moving_a_few_centimeters_paints_at_once(tmp_path):
    engine = _engine(tmp_path)
    scan = _room_scan()
    engine._maybe_insert_scan(scan, 0.0)  # noqa: SLF001
    with engine._lock:  # noqa: SLF001
        engine._pose = conv.Pose2D(0.05, 0.0, 0.0)  # noqa: SLF001
    engine._maybe_insert_scan(scan, 0.2)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001
    with engine._lock:  # noqa: SLF001
        engine._pose = conv.Pose2D(0.05, 0.0, math.radians(2.0))  # noqa: SLF001
    engine._maybe_insert_scan(scan, 0.4)  # noqa: SLF001
    assert engine._updates == 3  # noqa: SLF001


def test_scans_that_stopped_fitting_are_repainted_within_a_second(tmp_path):
    # Only a painted scan ends a run of misses; waiting half a minute for one
    # would read as lost and start a position search.
    engine = _engine(tmp_path)
    scan = _room_scan()
    engine._maybe_insert_scan(scan, 0.0)  # noqa: SLF001
    engine._note_paint("held_unmatched", 0.2, fit="miss")  # noqa: SLF001
    assert engine.paint_hold()["held_s"] > 0.0
    engine._maybe_insert_scan(scan, 0.5)  # noqa: SLF001
    assert engine._updates == 1  # noqa: SLF001
    engine._maybe_insert_scan(scan, 1.0)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001
    assert engine.paint_hold()["held_s"] == 0.0


def test_a_corrected_pose_is_painted_within_a_second(tmp_path):
    engine = _engine(tmp_path)
    scan = _room_scan()
    engine._maybe_insert_scan(scan, 0.0)  # noqa: SLF001
    with engine._lock:  # noqa: SLF001
        engine._set_corrected_pose_locked(conv.Pose2D(0.01, 0.0, 0.0))  # noqa: SLF001
    engine._maybe_insert_scan(scan, 1.0)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001
    # Painted from there now, so it waits again.
    engine._maybe_insert_scan(scan, 2.0)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001
