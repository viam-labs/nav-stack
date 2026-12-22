"""Asking a lidar's driver for only the points nav-stack keeps (``extra.crop``).

G2-Genie (2026-12-08): each Livox Mid-360 scan is about 20,000 points (234 KB
of PCD), and every SLAM tick read two over gRPC. At one spot 10% of a scan was
floor, 39% above 2 m and 30% the robot itself; cropped by the agibot driver
for SLAM's band it was 121 KB, and the rest of the crop drops the robot.
"""

from __future__ import annotations

import asyncio
import math
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.config import CLOUD_FRAME_CAMERA_OPTICAL, LidarConfig, SlamConfig
from src.geom import conversions as conv
from src.sensors.point_cloud_read import read_point_cloud

G2_FRONT = {
    "name": "lidar-front",
    "max_range": 10,
    "z_min": 0.15,
    "z_max": 2.0,
    "mount": {
        "x": 0.1672,
        "y": 0.2095,
        "z": 0.3686,
        "theta": 0.0,
        "pitch": 0.1738,
        "roll": 0.0026,
    },
}


def _g2_front(**over) -> LidarConfig:
    lidar = LidarConfig.from_dict({**G2_FRONT, **over})
    lidar.footprint_length_m = 0.627
    lidar.footprint_width_m = 0.646
    return lidar


def test_the_crop_carries_this_lidar_s_band_range_mount_and_body():
    assert _g2_front().driver_crop() == {
        "crop": {
            "z_min": 0.15,
            "z_max": 2.0,
            "min_range": 0.05,
            "max_range": 10.0,
            "mount": G2_FRONT["mount"] | {"theta": 0.0},
            "footprint": {"length": 0.627, "width": 0.646},
        }
    }


def test_no_crop_where_the_driver_cannot_judge_it_as_nav_stack_does():
    assert _g2_front(crop_in_driver=False).driver_crop() is None
    # Depth cameras are turned from optical axes first.
    optical = _g2_front(cloud_frame=CLOUD_FRAME_CAMERA_OPTICAL)
    assert optical.driver_crop() is None
    # Points already in base_link: no mount.
    assert "mount" not in _g2_front(points_in_base_link=True).driver_crop()["crop"]
    # No body to drop when the footprint is unknown or not cropped.
    assert "footprint" not in LidarConfig.from_dict(G2_FRONT).driver_crop()["crop"]
    assert (
        "footprint" not in _g2_front(crop_inside_footprint=False).driver_crop()["crop"]
    )


def _driver_keeps(points: np.ndarray, crop: dict) -> np.ndarray:
    """viam:agibot:g2-lidar's crop: Rz(theta) Ry(pitch) Rx(roll), then the offset."""
    m = crop.get("mount", {})
    ct, st = math.cos(m.get("theta", 0.0)), math.sin(m.get("theta", 0.0))
    cp, sp = math.cos(m.get("pitch", 0.0)), math.sin(m.get("pitch", 0.0))
    cr, sr = math.cos(m.get("roll", 0.0)), math.sin(m.get("roll", 0.0))
    rz = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    moved = points @ (rz @ ry @ rx).T + [m.get("x", 0), m.get("y", 0), m.get("z", 0)]
    reach = np.hypot(moved[:, 0], moved[:, 1])
    keep = (moved[:, 2] >= crop["z_min"]) & (moved[:, 2] <= crop["z_max"])
    keep &= (reach >= crop["min_range"]) & (reach <= crop["max_range"])
    fp = crop.get("footprint", {})
    if fp:
        keep &= ~(
            (np.abs(moved[:, 0]) <= fp["length"] / 2)
            & (np.abs(moved[:, 1]) <= fp["width"] / 2)
        )
    return points[keep]


def _scan(lidar: LidarConfig, points: np.ndarray) -> np.ndarray:
    base = conv.prepare_lidar_point_cloud(
        points,
        x=lidar.x,
        y=lidar.y,
        z=lidar.z,
        theta=lidar.theta,
        pitch=lidar.pitch,
        roll=lidar.roll,
        z_min=lidar.z_min,
        z_max=lidar.z_max,
        footprint_length_m=lidar.footprint_length_m,
        footprint_width_m=lidar.footprint_width_m,
    )
    return conv.points_to_scan(
        base,
        angle_min=-math.pi,
        angle_max=math.pi,
        num_bins=720,
        range_min=lidar.min_range,
        range_max=lidar.max_range,
    ).ranges


@pytest.mark.parametrize(
    "over", [{}, {"mount": {**G2_FRONT["mount"], "theta": 3.1336}}]
)
def test_a_cropped_cloud_makes_the_same_scan(over):
    """Whatever the driver drops, nav-stack would have dropped too."""
    rng = np.random.default_rng(7)
    # Floor, ceiling, the robot itself, far returns and walls, in the lidar's frame.
    points = np.column_stack(
        [rng.uniform(-14, 14, 20000), rng.uniform(-14, 14, 20000), rng.uniform(-1.5, 3.5, 20000)]
    )  # fmt: skip
    lidar = _g2_front(**over)
    kept = _driver_keeps(points, lidar.driver_crop()["crop"])
    assert len(kept) < 0.5 * len(points)
    np.testing.assert_array_equal(_scan(lidar, kept), _scan(lidar, points))


class _Cam:
    """A driver that may refuse ``extra``, or whose connection drops once."""

    def __init__(self, refuse: bool = False, fail: bool = False, drop: str = ""):
        self.refuse, self.fail, self.drop, self.calls = refuse, fail, drop, []

    async def get_point_cloud(self, *, timeout=None, extra=None):
        self.calls.append(extra)
        if self.drop and extra:
            error, self.drop = self.drop, ""
            raise RuntimeError(error)
        if self.fail or (self.refuse and extra):
            raise RuntimeError("unknown extra" if extra else "lidar offline")
        return (b"pcd", "pointcloud/pcd")


def test_a_driver_that_refuses_the_crop_three_times_is_read_whole():
    lidar, refused, strikes, logs = _g2_front(), set(), {}, []
    cam = _Cam(refuse=True)
    for _ in range(4):
        data = asyncio.run(
            read_point_cloud(
                cam,
                lidar,
                timeout=1.0,
                refused=refused,
                strikes=strikes,
                log=logs.append,
            )
        )
        assert data[0] == b"pcd"
    crop = lidar.driver_crop()
    assert cam.calls == [crop, None, crop, None, crop, None, None]
    assert refused == {"lidar-front"} and len(logs) == 1

    happy = _Cam()
    asyncio.run(read_point_cloud(happy, lidar, timeout=1.0, refused=set()))
    assert happy.calls == [lidar.driver_crop()]


@pytest.mark.parametrize(
    "error",
    [
        "Received GOAWAY frame, closing connection; error_code: 1",  # G2-Genie
        "Connection lost",  # G2-Genie
        "<Status.UNAVAILABLE: 14>",
        "resource not initialized",
    ],
)
def test_a_dropped_connection_is_not_taken_for_a_refusal(error):
    lidar, refused, strikes = _g2_front(), set(), {}
    cam = _Cam(drop=error)
    for _ in range(3):
        asyncio.run(
            read_point_cloud(cam, lidar, timeout=1.0, refused=refused, strikes=strikes)
        )
    crop = lidar.driver_crop()
    # The failed read is tried again whole; the next reads ask for the crop.
    assert cam.calls == [crop, None, crop, crop]
    assert refused == set() and strikes == {}


def test_a_lidar_that_is_down_is_not_taken_for_a_refusal():
    lidar, refused = _g2_front(), set()
    with pytest.raises(RuntimeError, match="lidar offline"):
        asyncio.run(
            read_point_cloud(_Cam(fail=True), lidar, timeout=1.0, refused=refused)
        )
    assert refused == set()

    slow = MagicMock()
    slow.get_point_cloud = AsyncMock(side_effect=TimeoutError())
    with pytest.raises(TimeoutError):
        asyncio.run(read_point_cloud(slow, lidar, timeout=1.0, refused=refused))
    assert slow.get_point_cloud.await_count == 1 and refused == set()


_PCD = (
    b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
    b"COUNT 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n3 0 0.5\n"
)


def test_slam_and_nav_ask_their_drivers_for_the_crop():
    from src.nav.io.viam_io import ViamWorldIO
    from src.slam_builtin.io_sensors import BuiltinSensors

    cfg = SlamConfig.from_dict({"base": "b", "lidars": [G2_FRONT], "shm_name": ""})
    lidar = cfg.lidars[0]
    cam = MagicMock()
    cam.get_point_cloud = AsyncMock(return_value=(_PCD, "pointcloud/pcd"))
    loop = asyncio.new_event_loop()
    try:
        sensors = BuiltinSensors(
            cfg=cfg,
            cameras={"lidar-front": cam},
            movement_sensor=None,
            heading_sensor=None,
            shm_lidar=None,
            loop=loop,
        )
        loop.run_until_complete(sensors._read_lidar_scan_grpc(cam, lidar))  # noqa: SLF001
        # SLAM also asks for the capture stamp (test_capture_stamps.py).
        assert cam.get_point_cloud.await_args.kwargs["extra"] == {
            **lidar.driver_crop(),
            "stamp": True,
        }

        cam.get_point_cloud.reset_mock()
        world = ViamWorldIO(
            slam=MagicMock(),
            base=MagicMock(),
            loop=loop,
            cameras={"lidar-front": cam},
            lidars=[lidar],
        )
        loop.run_until_complete(world._read_lidar_scan_grpc(cam, lidar))  # noqa: SLF001
        assert cam.get_point_cloud.await_args.kwargs["extra"] == lidar.driver_crop()
    finally:
        loop.close()
