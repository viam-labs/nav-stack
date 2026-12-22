"""Timing polled lidar scans by the driver's capture stamp (``lidar_capture_stamps``).

GetPointCloud returns the newest finished scan, so a polled read is up to a
scan period plus the sweep after the points were measured. On an AgiBot X2
recording that put the scans about 0.1 s late against odometry; correcting
it took SLAM's median position error from 2.7-7 m to 0.5-0.8 m.
``viam:agibot:x2-lidar`` begins the PCD with ``# stamp_ns <n>`` (the first
point) when ``extra`` has ``"stamp": true``, and its ``time`` field gives
each point's seconds after the first.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.sensors.point_cloud_read import read_point_cloud

# A live X2 cloud's header (2026-12-14), with its sweep: point times 0-95 ms.
STAMP_NS = 1797286091116085000


def _x2_pcd(stamp_ns=STAMP_NS, times=True, n=400) -> bytes:
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-3, 3, (n, 3)).astype(np.float32)
    fields = ["x", "y", "z", "intensity"] + (["time"] if times else [])
    cols = [xyz, np.full((n, 1), 7.0, np.float32)]
    if times:
        cols.append(np.linspace(0.0, 0.0948, n, dtype=np.float32)[:, None])
    body = np.hstack(cols).astype("<f4").tobytes()
    head = "" if stamp_ns is None else f"# stamp_ns {stamp_ns}\n"
    k = len(fields)
    head += (
        f"VERSION .7\nFIELDS {' '.join(fields)}\nSIZE {' '.join(['4'] * k)}\n"
        f"TYPE {' '.join(['F'] * k)}\nCOUNT {' '.join(['1'] * k)}\nWIDTH {n}\n"
        f"HEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    return head.encode() + body


def test_the_sweep_middle_is_the_stamp_plus_the_mean_point_time():
    raw = _x2_pcd()
    assert conv.pcd_sweep_middle_s(raw) == pytest.approx(
        STAMP_NS * 1e-9 + 0.0474, abs=1e-4
    )
    # The comment does not change the points.
    assert conv.parse_pcd(raw).shape == (400, 3)
    np.testing.assert_array_equal(
        conv.parse_pcd(raw), conv.parse_pcd(_x2_pcd(stamp_ns=None))
    )
    # No time field: the stamp itself. No stamp: nothing.
    assert conv.pcd_sweep_middle_s(_x2_pcd(times=False)) == pytest.approx(
        STAMP_NS * 1e-9
    )
    assert conv.pcd_sweep_middle_s(_x2_pcd(stamp_ns=None)) is None
    ascii_pcd = (
        b"# stamp_ns 2000000000\nVERSION 0.7\nFIELDS x y z time\nSIZE 4 4 4 4\n"
        b"TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
        b"1 0 0 0.0\n2 0 0 0.1\n"
    )
    assert conv.pcd_sweep_middle_s(ascii_pcd) == pytest.approx(2.05)


class _Cam:
    def __init__(self):
        self.calls = []

    async def get_point_cloud(self, *, timeout=None, extra=None):
        self.calls.append(extra)
        return (b"pcd", "pointcloud/pcd")


def test_only_a_read_that_asks_carries_the_stamp_request():
    from src.config import LidarConfig

    plain = LidarConfig.from_dict({"name": "l", "crop_in_driver": False})
    cam = _Cam()
    asyncio.run(read_point_cloud(cam, plain, timeout=1.0, refused=set()))
    asyncio.run(read_point_cloud(cam, plain, timeout=1.0, refused=set(), stamp=True))
    assert cam.calls == [None, {"stamp": True}]
    # A driver taken to refuse ``extra`` is read plain.
    asyncio.run(read_point_cloud(cam, plain, timeout=1.0, refused={"l"}, stamp=True))
    assert cam.calls[-1] is None


@pytest.fixture
def sensors():
    from src.slam_builtin.io_sensors import BuiltinSensors

    made = []

    def make(**extra):
        cfg = SlamConfig.from_dict(
            {
                "base": "b",
                "shm_name": "",
                "lidars": [{"name": "l", "crop_in_driver": False}],
                **extra,
            }
        )
        cam = MagicMock()
        loop = asyncio.new_event_loop()
        made.append(loop)
        s = BuiltinSensors(
            cfg=cfg,
            cameras={"l": cam},
            movement_sensor=None,
            heading_sensor=None,
            shm_lidar=None,
            loop=loop,
        )
        logs = []
        s._log = logs.append  # noqa: SLF001
        return s, cfg.lidars[0], cam, loop, logs

    yield make
    for loop in made:
        loop.close()


def _read(s, lidar, cam, loop, raw):
    cam.get_point_cloud = AsyncMock(return_value=(raw, "pointcloud/pcd"))
    return loop.run_until_complete(s._read_lidar_scan_grpc(cam, lidar))  # noqa: SLF001


def test_a_stamped_scan_is_timed_at_its_sweep_middle(sensors):
    s, lidar, cam, loop, logs = sensors()
    # Measured 0.12 s before now, by this machine's clock.
    first_point = time.time() - 0.12 - 0.0474
    before = time.monotonic()
    scan = _read(s, lidar, cam, loop, _x2_pcd(stamp_ns=int(first_point * 1e9)))
    assert cam.get_point_cloud.await_args.kwargs["extra"] == {"stamp": True}
    assert scan.captured_at == pytest.approx(before - 0.12, abs=0.02)
    got = s._take_lidar_read(_done({"l": scan}), sent=before)  # noqa: SLF001
    assert "l" in got
    assert s._read_captured_at["l"] == scan.captured_at  # noqa: SLF001
    assert any("capture stamp" in line for line in logs)
    stats = s.stamp_debug()["l"]
    assert stats["used"] and 100 < stats["last_age_ms"] < 140


@pytest.mark.parametrize("offset_s", [-3.0, 0.7, 40.0])
def test_a_stamp_from_a_clock_that_disagrees_keeps_the_read_time(sensors, offset_s):
    s, lidar, cam, loop, logs = sensors()
    first_point = time.time() - 0.1 - offset_s
    scan = _read(s, lidar, cam, loop, _x2_pcd(stamp_ns=int(first_point * 1e9)))
    assert scan.captured_at is None
    s._take_lidar_read(_done({"l": scan}), sent=12.5)  # noqa: SLF001
    assert s._read_captured_at["l"] == 12.5  # noqa: SLF001
    assert len([line for line in logs if "disagree" in line]) == 1
    _read(s, lidar, cam, loop, _x2_pcd(stamp_ns=int(first_point * 1e9) + 1))
    assert len([line for line in logs if "disagree" in line]) == 1  # said once
    assert s.stamp_debug()["l"]["used"] is False


def test_no_stamp_or_the_setting_off_keeps_the_read_time(sensors):
    s, lidar, cam, loop, _logs = sensors()
    assert _read(s, lidar, cam, loop, _x2_pcd(stamp_ns=None)).captured_at is None
    assert s.stamp_debug() == {}
    s, lidar, cam, loop, _logs = sensors(lidar_capture_stamps=False)
    _read(s, lidar, cam, loop, _x2_pcd(stamp_ns=None))
    assert cam.get_point_cloud.await_args.kwargs.get("extra") is None


def _done(value):
    import concurrent.futures

    fut = concurrent.futures.Future()
    fut.set_result(value)
    return fut
