"""The arc a lidar's returns come from, in SLAM ``get_status`` ``lidars[].coverage``.

AgiBot D2 Max (2026-12-22, 1.10.1): its lidar is a dome that faces ahead and
sees nothing behind it (two scans of about 70,000 returns each: none behind
the body, the kept ones within 86 degrees of straight ahead). The status
said only where it was mounted and how far it reached, so nav-stack-ui drew
its reach as a full turn, behind the robot included.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.config import SlamConfig
from src.slam_builtin.scan_coverage import READY_SCANS, ScanCoverage


def _ring(mount, lo_deg, hi_deg, *, radius=3.0, step_deg=0.5, jitter=0.0):
    """Points ``radius`` from ``mount`` at every ``step_deg`` of bearing."""
    deg = np.arange(lo_deg, hi_deg + 1e-9, step_deg)
    r = radius + jitter
    a = np.radians(deg)
    return np.stack([mount[0] + r * np.cos(a), mount[1] + r * np.sin(a)], axis=1)


def _fed(points_of, mount=(0.0, 0.0), scans=READY_SCANS) -> ScanCoverage:
    """A counter given ``scans`` scans; ``points_of(i)`` is scan ``i``'s points."""
    coverage = ScanCoverage()
    for i in range(scans):
        coverage.add(points_of(i), mount)
    return coverage


def test_a_lidar_that_faces_ahead_covers_the_half_turn_in_front():
    mount = (0.36, 0.0)
    arc = _fed(lambda i: _ring(mount, -88, 88, jitter=i * 0.01), mount).arc()
    assert arc["center_deg"] == pytest.approx(0.0, abs=2.5)
    # Whole 5 degree bins: a little wider than the returns, never narrower.
    assert 176.0 <= arc["width_deg"] <= 185.0
    assert arc["scans"] == READY_SCANS


def test_a_lidar_that_turns_all_round_covers_the_full_turn():
    arc = _fed(lambda i: _ring((0.0, 0.0), -180, 179.5, jitter=i * 0.01)).arc()
    assert arc == {"center_deg": 0.0, "width_deg": 360.0, "scans": READY_SCANS}


def test_something_in_the_way_does_not_narrow_an_all_round_lidar():
    # A mast hides 30 degrees behind it: still all round.
    def scan(i):
        return np.vstack(
            [
                _ring((0.0, 0.0), -180, -170, jitter=i * 0.01),
                _ring((0.0, 0.0), -140, 179.5, jitter=i * 0.01),
            ]
        )

    assert _fed(scan).arc()["width_deg"] == 360.0


@pytest.mark.parametrize("facing_deg", [90.0, 180.0, -135.0])
def test_the_arc_is_centered_where_the_lidar_faces(facing_deg):
    arc = _fed(
        lambda i: _ring((0.0, 0.0), facing_deg - 43, facing_deg + 43, jitter=i * 0.01)
    ).arc()
    off = math.remainder(arc["center_deg"] - facing_deg, 360.0)
    assert abs(off) <= 2.5
    assert 86.0 <= arc["width_deg"] <= 95.0


def test_bearings_are_about_the_mount_not_the_body_center():
    # A wall beside the robot, level with the body center: 90 degrees left of
    # the body, but behind a lidar mounted 0.36 m ahead.
    mount = (0.36, 0.0)

    def scan(i):
        beside = np.stack([np.zeros(40), np.linspace(1.0, 2.0, 40) + i * 0.001], axis=1)
        return np.vstack([_ring(mount, -60, 60, jitter=i * 0.01), beside])

    arc = _fed(scan, mount).arc()
    # Seen from -60 to past 90 degrees (the wall is at 100-110 about the mount).
    assert arc["width_deg"] >= 165.0
    assert arc["center_deg"] > 15.0


def test_nothing_is_reported_until_enough_scans_have_come():
    mount = (0.0, 0.0)
    coverage = _fed(
        lambda i: _ring(mount, -40, 40, jitter=i * 0.01), scans=READY_SCANS - 1
    )
    assert coverage.arc() is None
    coverage.add(_ring(mount, -40, 40, jitter=7.0), mount)
    assert coverage.arc() is not None
    assert ScanCoverage().arc() is None


def test_stray_returns_do_not_widen_the_arc():
    mount = (0.0, 0.0)

    def scan(i):
        ahead = _ring(mount, -43, 43, jitter=i * 0.01)
        # One return behind in every scan, and a burst behind in two scans.
        strays = [[-2.0 - i * 0.01, 0.01]]
        if i in (4, 9):
            strays += [[-3.0, 1.0 + k * 0.01] for k in range(20)]
        return np.vstack([ahead, np.asarray(strays)])

    arc = _fed(scan).arc()
    assert 86.0 <= arc["width_deg"] <= 95.0
    assert abs(arc["center_deg"]) <= 2.5


def test_returns_right_beside_the_mount_are_left_out():
    mount = (0.36, 0.0)

    def scan(i):
        # The floor and the robot's own nose, all round the lidar at 0.1 m.
        near = _ring(mount, -180, 179.5, radius=0.1, jitter=i * 0.001)
        return np.vstack([_ring(mount, -43, 43, jitter=i * 0.01), near])

    assert _fed(scan, mount).arc()["width_deg"] <= 95.0


def test_the_same_scan_twice_running_counts_once():
    coverage = ScanCoverage()
    same = _ring((0.0, 0.0), -40, 40)
    for _ in range(READY_SCANS * 2):
        coverage.add(same, (0.0, 0.0))
    assert coverage.scans == 1 and coverage.arc() is None


def test_a_changed_mount_starts_the_count_over():
    coverage = _fed(lambda i: _ring((0.0, 0.0), -40, 40, jitter=i * 0.01))
    assert coverage.arc() is not None
    coverage.add(_ring((0.2, 0.0), 140, 220), (0.2, 0.0))
    assert coverage.scans == 1 and coverage.arc() is None
    # Turned where it stands (x, y, z, theta, pitch, roll): the old count
    # was of points placed by the old turn.
    turned = ScanCoverage()
    for i in range(READY_SCANS):
        turned.add(_ring((0.2, 0.0), -40, 40, jitter=i * 0.01), (0.2, 0, 0.1, 0, 0, 0))
    assert turned.arc() is not None
    turned.add(_ring((0.2, 0.0), 50, 130), (0.2, 0, 0.1, 1.57, 0, 0))
    assert turned.scans == 1 and turned.arc() is None


def test_empty_and_malformed_scans_are_ignored():
    coverage = ScanCoverage()
    coverage.add(np.empty((0, 2)), (0.0, 0.0))
    coverage.add(np.array([1.0, 2.0]), (0.0, 0.0))
    coverage.add(np.array([[np.nan, 1.0], [np.inf, 2.0]]), (0.0, 0.0))
    assert coverage.scans == 0


# --- through the sensor reader ---------------------------------------------

# The D2 Max's lidar mount, from its frame system (2026-12-22).
D2_MOUNT = {
    "x": 0.3614,
    "y": 0.0056,
    "z": 0.0166,
    "roll": 1.5550636,
    "pitch": 0.2608959,
    "theta": 1.5634375,
}


def _pcd(xyz: np.ndarray) -> bytes:
    n = len(xyz)
    head = (
        "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    return head.encode() + np.asarray(xyz, dtype="<f4").tobytes()


def _dome_cloud(seed: int, n: int = 6000) -> np.ndarray:
    """A dome lidar's cloud in its own frame: returns only on its +Z side."""
    rng = np.random.default_rng(seed)
    azimuth = rng.uniform(-math.pi, math.pi, n)
    elevation = np.radians(rng.uniform(1.0, 89.0, n))
    reach = rng.uniform(1.0, 6.0, n)
    return np.stack(
        [
            reach * np.cos(elevation) * np.cos(azimuth),
            reach * np.cos(elevation) * np.sin(azimuth),
            reach * np.sin(elevation),
        ],
        axis=1,
    )


def _sensors(lidar: dict):
    from src.slam_builtin.io_sensors import BuiltinSensors

    cfg = SlamConfig.from_dict({"base": "b", "shm_name": "", "lidars": [lidar]})
    loop = asyncio.new_event_loop()
    sensors = BuiltinSensors(
        cfg=cfg,
        cameras={lidar["name"]: MagicMock()},
        movement_sensor=None,
        heading_sensor=None,
        shm_lidar=None,
        loop=loop,
    )
    return sensors, cfg.lidars[0], loop


def test_a_d2_max_dome_lidar_reads_as_the_half_turn_ahead():
    sensors, lidar, loop = _sensors(
        {"name": "lidar", "scan_source": "point_cloud", "mount": D2_MOUNT}
    )
    try:
        assert sensors.coverage_debug() == {}
        for i in range(READY_SCANS):
            scan = sensors._pcd_to_scan(_pcd(_dome_cloud(i)), lidar)  # noqa: SLF001
            sensors._note_coverage(lidar, scan)  # noqa: SLF001
        arc = sensors.coverage_debug()["lidar"]
    finally:
        loop.close()
    assert abs(arc["center_deg"]) <= 5.0
    assert 170.0 <= arc["width_deg"] <= 195.0


def test_a_flat_all_round_lidar_reads_as_the_full_turn():
    sensors, lidar, loop = _sensors({"name": "lidar", "scan_source": "point_cloud"})
    try:
        for i in range(READY_SCANS):
            ring = _ring((0.0, 0.0), -180, 179.5, radius=4.0, jitter=i * 0.01)
            cloud = np.hstack([ring, np.full((len(ring), 1), 0.3)])
            scan = sensors._pcd_to_scan(_pcd(cloud), lidar)  # noqa: SLF001
            sensors._note_coverage(lidar, scan)  # noqa: SLF001
        arc = sensors.coverage_debug()["lidar"]
    finally:
        loop.close()
    assert arc["width_deg"] == 360.0


def test_a_scan_slam_takes_is_counted():
    """``get_scan`` feeds the counter with each new scan it is handed."""
    sensors, lidar, loop = _sensors({"name": "lidar", "scan_source": "point_cloud"})
    try:
        ring = _ring((0.0, 0.0), -40, 40, radius=4.0)
        cloud = np.hstack([ring, np.full((len(ring), 1), 0.3)])
        scan = sensors._pcd_to_scan(_pcd(cloud), lidar)  # noqa: SLF001
        sensors._read_lidar_scans = lambda lidars, max_age_s: {"lidar": scan}  # noqa: SLF001
        assert sensors.get_scan(2.0, fresh=True) is not None
        assert sensors._coverage["lidar"].scans == 1  # noqa: SLF001
    finally:
        loop.close()


def test_counting_never_costs_slam_a_scan():
    sensors, lidar, loop = _sensors({"name": "lidar", "scan_source": "point_cloud"})
    try:
        broken = SimpleNamespace(cloud_xy="not points")
        sensors._note_coverage(lidar, broken)  # noqa: SLF001
        assert sensors.coverage_debug() == {}
    finally:
        loop.close()


def test_get_status_gives_each_lidar_its_coverage(tmp_path: Path):
    pytest.importorskip("viam")
    from src.models.slam import SlamService
    from src.nav.stores.maps import MapStore

    slam = SlamService("slam")
    slam._map_store = MapStore(str(tmp_path))  # noqa: SLF001
    slam._cfg = SlamConfig.from_dict(  # noqa: SLF001
        {"base": "b", "lidars": [{"name": "front"}, {"name": "rear"}]}
    )
    slam._manager = MagicMock()  # noqa: SLF001
    slam._manager.slam_diagnostics.return_value = {}  # noqa: SLF001
    arc = {"center_deg": 0.0, "width_deg": 180.0, "scans": 400}
    slam._builtin_sensors = SimpleNamespace(coverage_debug=lambda: {"front": arc})  # noqa: SLF001

    status = asyncio.run(
        slam.do_command({"command": "get_status", "probe_sensors": False})
    )

    by_name = {entry["name"]: entry for entry in status["lidars"]}
    assert by_name["front"]["coverage"] == arc
    # Too few scans yet: nothing to draw from.
    assert by_name["rear"]["coverage"] is None
