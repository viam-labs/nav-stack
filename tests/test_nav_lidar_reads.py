"""Nav reads its lidars without waiting, and always sees through all of them.

G2-Genie (2026-12-08): nav read its two Livox lidars itself and waited up to
50 ms a lidar for each read it started, which took longer than that, so its
10 Hz control turn could spend 100 ms waiting. A turn that got one lidar's
new scan while the other's read was out saw the robot's surroundings through
that one lidar alone.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from unittest.mock import MagicMock

import numpy as np

from src.config import LidarConfig
from src.geom import conversions as conv
from src.nav.io.viam_io import ViamWorldIO


def _wall_pcd(x: float) -> bytes:
    """A wall across the lidar's +x axis, ``x`` meters ahead of it."""
    rows = "\n".join(f"{x:.3f} {y:.3f} 0.5" for y in np.linspace(-1.0, 1.0, 41))
    return (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
        "COUNT 1 1 1\nWIDTH 41\nHEIGHT 1\nPOINTS 41\nDATA ascii\n" + rows + "\n"
    ).encode()


class _Cam:
    """A lidar whose reads take ``delay_s``; its wall is ``x`` meters out."""

    def __init__(self, x: float, delay_s: float = 0.15, hang: bool = False):
        self.x, self.delay_s, self.hang = x, delay_s, hang
        self.sent: list[float] = []
        self.release = threading.Event()

    async def get_point_cloud(self, **_kwargs):
        self.sent.append(time.monotonic())
        if self.hang:
            await asyncio.get_running_loop().run_in_executor(None, self.release.wait)
            return (b"",)
        await asyncio.sleep(self.delay_s)
        return (_wall_pcd(self.x), "pointcloud/pcd")


def _world(cams: dict, lidars: list):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    world = ViamWorldIO(
        slam=MagicMock(),
        base=MagicMock(),
        loop=loop,
        cameras=cams,
        lidars=lidars,
    )
    world.get_pose = MagicMock(return_value=conv.Pose2D(0.0, 0.0, 0.0))
    return world, loop, thread


def _stop(world, loop, thread):
    read = world._lidar_read  # noqa: SLF001
    if read is not None:
        read[0].cancel()
    time.sleep(0.05)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2.0)
    loop.close()


def _front_and_back():
    return [
        LidarConfig(name="front", scan_source="point_cloud", shm_name=None),
        LidarConfig(
            name="back", scan_source="point_cloud", shm_name=None, theta=math.pi
        ),
    ]


def _sees(scan, bearing_deg: float) -> float:
    """Range at a bearing in the base frame (deg, 0 = ahead)."""
    pts = scan.to_points()
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    near = np.abs(((ang - bearing_deg) + 180.0) % 360.0 - 180.0) < 5.0
    return (
        float(np.median(np.hypot(pts[near, 0], pts[near, 1])))
        if near.any()
        else math.nan
    )


def test_nav_never_waits_and_always_sees_both_lidars():
    front, back = _Cam(2.0), _Cam(3.0)
    world, loop, thread = _world({"front": front, "back": back}, _front_and_back())
    try:
        first = None
        waits, scans = [], 0
        t_end = time.monotonic() + 1.2
        while time.monotonic() < t_end:
            t0 = time.monotonic()
            scan = world.get_scan(2.0)
            waited = time.monotonic() - t0
            if first is None:
                first = waited
            else:
                waits.append(waited)
            if scan is not None:
                scans += 1
                # Wall 2 m ahead from the front lidar, 3 m behind from the back.
                assert abs(_sees(scan, 0.0) - 2.0) < 0.05
                assert abs(_sees(scan, 180.0) - 3.0) < 0.05
            time.sleep(0.03)  # the rest of a control turn
        assert first <= 0.1
        assert max(waits) < 0.04  # it had waited up to 0.05 s a lidar
        assert scans >= 20
        # Both lidars are read together, a read every ~0.15 s.
        assert len(front.sent) >= 5
        for a, b in zip(front.sent, back.sent):
            assert abs(a - b) < 0.01
    finally:
        _stop(world, loop, thread)


def test_a_newer_scan_replaces_the_merged_cache_at_once():
    front = _Cam(2.0, delay_s=0.0)
    world, loop, thread = _world({"front": front}, _front_and_back()[:1])
    try:
        first = world.get_scan(2.0)
        assert first is not None and abs(_sees(first, 0.0) - 2.0) < 0.05
        front.x = 1.5  # something stepped in front, the robot did not move
        t_end = time.monotonic() + 0.5
        latest = first
        while time.monotonic() < t_end and abs(_sees(latest, 0.0) - 1.5) > 0.05:
            time.sleep(0.02)
            latest = world.get_scan(2.0)
        assert abs(_sees(latest, 0.0) - 1.5) < 0.05
    finally:
        _stop(world, loop, thread)


def test_a_lidar_s_old_scan_is_dropped_after_max_age():
    front = _Cam(2.0, delay_s=0.0)
    world, loop, thread = _world({"front": front}, _front_and_back()[:1])
    try:
        assert world.get_scan(2.0) is not None
        scan, _sent = world._lidar_latest["front"]  # noqa: SLF001
        world._lidar_latest["front"] = (scan, time.monotonic() - 5.0)  # noqa: SLF001
        lidar = world._lidars[0]  # noqa: SLF001
        assert world._read_lidar_scan_sync(lidar, max_age_s=2.0) is None  # noqa: SLF001
    finally:
        _stop(world, loop, thread)


def test_a_lidar_with_live_shared_memory_is_not_read_over_grpc():
    front = _Cam(2.0, delay_s=0.0)
    world, loop, thread = _world({"front": front}, _front_and_back()[:1])
    try:
        world._shm_seen_at["front"] = time.monotonic()  # noqa: SLF001
        world._poll_lidar_reads()  # noqa: SLF001
        time.sleep(0.05)
        assert front.sent == []
    finally:
        _stop(world, loop, thread)


def test_a_hung_camera_does_not_pile_up_reads():
    hung = _Cam(2.0, hang=True)
    world, loop, thread = _world({"front": hung}, _front_and_back()[:1])
    world._LIDAR_RPC_STUCK_S = 0.2  # noqa: SLF001
    try:
        t0 = time.monotonic()
        assert world.get_scan(2.0) is None
        assert time.monotonic() - t0 < 0.4
        assert world.get_scan(2.0) is None
        assert len(hung.sent) == 1
        time.sleep(0.25)
        world.get_scan(2.0)
        assert len(hung.sent) == 2
    finally:
        hung.release.set()
        _stop(world, loop, thread)
