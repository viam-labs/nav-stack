"""SLAM and nav share lidar reads, decode them off the event loop, and do not
re-read a lidar that has not published a new frame.

G2-Genie (2026-12-08, 1.6.0-rc8): SLAM and nav each kept reads of both Livox
lidars going and decoded every cloud on the module's event loop, which also
runs the odometry sampler: odometry ran at about 10 readings a second (target
20) with the robot parked.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np

from src.config import LidarConfig, SlamConfig
from src.geom import conversions as conv
from src.nav.io.viam_io import ViamWorldIO
from src.sensors import lidar_feed
from src.slam_builtin.io_sensors import BuiltinSensors


def _wall_pcd(x: float) -> bytes:
    rows = "\n".join(f"{x:.3f} {y:.3f} 0.5" for y in np.linspace(-1.0, 1.0, 41))
    return (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
        "COUNT 1 1 1\nWIDTH 41\nHEIGHT 1\nPOINTS 41\nDATA ascii\n" + rows + "\n"
    ).encode()


def _loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop, thread


def _stop(loop, thread, *readers):
    for reader in readers:
        read = getattr(reader, "_lidar_read", None)
        if read is not None:
            read[0].cancel()
    time.sleep(0.05)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2.0)
    loop.close()


def _sensors(loop, cam):
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidars": [{"name": "front", "scan_source": "point_cloud", "shm_name": ""}],
        }
    )
    return BuiltinSensors(
        cfg=cfg,
        cameras={"front": cam},
        movement_sensor=None,
        heading_sensor=None,
        shm_lidar=None,
        loop=loop,
    )


def test_slam_decodes_off_the_event_loop_and_publishes_what_it_read():
    loop, thread = _loop()
    cam = MagicMock()
    cam.get_point_cloud = AsyncMock(return_value=(_wall_pcd(2.0), "pointcloud/pcd"))
    sensors = _sensors(loop, cam)
    decoded_on = []
    parse = sensors._pcd_to_scan  # noqa: SLF001

    def _parse(raw, lidar):
        decoded_on.append(threading.current_thread())
        return parse(raw, lidar)

    sensors._pcd_to_scan = _parse  # noqa: SLF001
    try:
        before = time.monotonic()
        scan = sensors.get_scan(2.0, fresh=True)
        assert scan is not None
        assert decoded_on and all(t is not thread for t in decoded_on)
        raw, sent, _seq = lidar_feed.latest("front")
        assert raw == _wall_pcd(2.0) and before <= sent <= time.monotonic()
    finally:
        sensors.close()
        _stop(loop, thread, sensors)


def test_slam_does_not_re_read_a_lidar_that_repeats_its_frame():
    loop, thread = _loop()
    cam = MagicMock()
    cam.get_point_cloud = AsyncMock(return_value=(_wall_pcd(2.0), "pointcloud/pcd"))
    sensors = _sensors(loop, cam)
    sensors._SCAN_MIN_REFETCH_S = 0.0  # noqa: SLF001
    try:
        t_end = time.monotonic() + 0.5
        while time.monotonic() < t_end:
            sensors.get_scan(2.0, fresh=True)
            time.sleep(0.005)
        # Back to back that was ~100 reads; nothing new each time, ~50 ms apart.
        assert cam.get_point_cloud.await_count <= 14
    finally:
        sensors.close()
        _stop(loop, thread, sensors)


def _world(loop, cam, *, pose_at=None):
    world = ViamWorldIO(
        slam=MagicMock(),
        base=MagicMock(),
        loop=loop,
        cameras={"front": cam},
        lidars=[LidarConfig(name="front", scan_source="point_cloud", shm_name=None)],
        pose_at_provider=pose_at,
    )
    world.get_pose = MagicMock(return_value=conv.Pose2D(0.0, 0.0, 0.0))
    return world


def _ahead(scan) -> float:
    pts = scan.to_points()
    near = np.abs(np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))) < 5.0
    return float(np.median(pts[near, 0]))


def test_nav_uses_slam_s_frames_while_they_are_fresh():
    loop, thread = _loop()
    cam = MagicMock()
    cam.get_point_cloud = AsyncMock(return_value=(_wall_pcd(3.0), "pointcloud/pcd"))
    asked = []
    world = _world(loop, cam, pose_at=lambda t: asked.append(t) or None)
    try:
        sent = time.monotonic() - 0.1
        lidar_feed.publish("front", _wall_pcd(2.0), sent)
        scan = None
        t_end = time.monotonic() + 0.5
        while scan is None and time.monotonic() < t_end:
            scan = world.get_scan(2.0)
            time.sleep(0.01)
        assert scan is not None and math.isclose(_ahead(scan), 2.0, abs_tol=0.05)
        assert cam.get_point_cloud.await_count == 0
        # Placed from when SLAM sent its read.
        assert world._lidar_latest["front"][1] == sent  # noqa: SLF001

        # SLAM stops reading it: nav reads the lidar itself.
        lidar_feed.publish("front", _wall_pcd(2.0), time.monotonic() - 5.0)
        t_end = time.monotonic() + 1.0
        while cam.get_point_cloud.await_count == 0 and time.monotonic() < t_end:
            world.get_scan(2.0)
            time.sleep(0.02)
        assert cam.get_point_cloud.await_count >= 1
    finally:
        _stop(loop, thread, world)
