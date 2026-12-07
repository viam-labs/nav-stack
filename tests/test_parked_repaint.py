"""Mapping: a robot standing still repaints a view it has painted only rarely."""

from __future__ import annotations

import math

import numpy as np

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import BuiltinSlamEngine
from src.slam_builtin.scan_change import view_changed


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


def _with_object(
    scan: conv.LaserScan2D, bearing_deg: float, dist_m: float, width_m: float
) -> conv.LaserScan2D:
    """``scan`` with something ``width_m`` across at ``dist_m``, ``bearing_deg``."""
    ranges = np.array(scan.ranges, dtype=float)
    inc = scan.angle_increment
    ang = scan.angle_min + (np.arange(ranges.size) + 0.5) * inc
    half = math.atan2(width_m / 2.0, dist_m)
    off = np.abs((ang - math.radians(bearing_deg) + math.pi) % (2 * math.pi) - math.pi)
    hit = off <= half
    ranges[hit] = np.minimum(ranges[hit], dist_m)
    return conv.LaserScan2D(ranges, scan.angle_min, inc, scan.range_min, scan.range_max)


def test_noise_and_one_stray_return_are_no_change():
    room = _room_scan()
    rng = np.random.default_rng(3)
    noisy = room.ranges + rng.normal(0.0, 0.02, room.ranges.size)
    noisy[[40, 300, 610]] = [0.9, 1.4, 2.2]  # edge flicker: single beams
    inc = room.angle_increment
    assert not view_changed(room.ranges, noisy, inc)
    gone = room.ranges.copy()
    gone[[100, 101]] = np.inf  # two beams that came back with nothing
    assert not view_changed(room.ranges, gone, inc)


def test_a_person_or_an_opened_door_is_a_change():
    room = _room_scan()
    inc = room.angle_increment
    person = _with_object(room, 30.0, 1.5, 0.4)
    assert view_changed(room.ranges, person.ranges, inc)
    assert view_changed(person.ranges, room.ranges, inc)  # and walking off
    door = room.ranges.copy()
    ang = room.angle_min + (np.arange(door.size) + 0.5) * inc
    door[np.abs(ang - math.radians(90.0)) <= math.atan2(0.45, 3.0)] = 7.5
    assert view_changed(room.ranges, door, inc)


def test_far_changes_and_masked_beams_wait_for_the_parked_repaint():
    room = _room_scan(half=12.0)
    inc = room.angle_increment
    far = _with_object(room, 0.0, 10.0, 1.0)
    assert not view_changed(room.ranges, far.ranges, inc)
    # A person blanked out of the painted scan (NaN) says nothing either way.
    person = _with_object(_room_scan(), 30.0, 1.5, 0.4)
    masked = person.ranges.copy()
    masked[person.ranges < 2.0] = np.nan
    assert not view_changed(masked, person.ranges, _room_scan().angle_increment)


def test_a_small_turn_lines_the_beams_up_again():
    # In a corridor 2 m wide the walls run past at a grazing angle, where a
    # 1.5 deg turn moves a return by a meter: only lined-up beams compare.
    hall = _room_scan()
    ang = hall.angle_min + (np.arange(hall.ranges.size) + 0.5) * hall.angle_increment
    ranges = np.minimum(1.0 / np.maximum(np.abs(np.sin(ang)), 1e-9), 20.0)
    turned = np.roll(ranges, -3)  # beam i now looks where beam i + 3 did
    inc = hall.angle_increment
    assert view_changed(ranges, turned, inc)
    assert not view_changed(ranges, turned, inc, shift_bins=3)


def test_a_parked_robot_repaints_at_once_when_someone_walks_up(tmp_path):
    engine = _engine(tmp_path)
    room = _room_scan()
    engine._maybe_insert_scan(room, 0.0)  # noqa: SLF001
    engine._maybe_insert_scan(room, 5.0)  # noqa: SLF001
    assert engine._updates == 1  # noqa: SLF001
    person = _with_object(room, -60.0, 1.2, 0.4)
    engine._maybe_insert_scan(person, 6.0)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001
    # Still there and not moving: nothing new to paint.
    engine._maybe_insert_scan(person, 8.0)  # noqa: SLF001
    assert engine._updates == 2  # noqa: SLF001
    # Gone again: painted at once, so the map clears where they stood.
    engine._maybe_insert_scan(room, 9.0)  # noqa: SLF001
    assert engine._updates == 3  # noqa: SLF001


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
