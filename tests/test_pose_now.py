"""Navigation's pose keeps moving with odometry while SLAM's turn is busy.

G2-Genie (2026-12-08, 1.6.0-rc6): SLAM's update loop took 1-2.4 s a turn while
driving (painting the scans held during a spin, heading recovery, matching,
with loop closure and a 23 s map rebuild beside it). Navigation read SLAM's
pose, which only moves at the end of a turn, so it drove at 0.6 m/s on a pose
frozen for up to 2.3 s and then saw it jump 1.07 m and 26 degrees.
"""

from __future__ import annotations

import asyncio
import math
import time
from unittest.mock import MagicMock

import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import BuiltinSlamEngine
from src.slam_builtin.io_sensors import BuiltinSensors


def _reading(x: float, y: float, theta: float) -> conv.OdomReading:
    return conv.OdomReading(vx=0.0, vy=0.0, vtheta=0.0, pose=conv.Pose2D(x, y, theta))


def _sensors() -> BuiltinSensors:
    cfg = SlamConfig.from_dict({"base": "b", "lidar": "front"})
    sensors = BuiltinSensors(
        cfg=cfg,
        cameras={},
        movement_sensor=None,
        heading_sensor=None,
        shm_lidar=None,
        loop=asyncio.new_event_loop(),
    )
    sensors._sampler_closed = True  # noqa: SLF001 - readings are fed by hand
    return sensors


def test_the_sampler_reports_odometry_since_the_tick_s_reading():
    sensors = _sensors()
    assert sensors.odom_motion_since_taken() is None
    # Facing +y in the odometry frame.
    sensors._record_sample(_reading(1.0, 2.0, math.pi / 2), 10.0)  # noqa: SLF001
    assert sensors._take_sample() is not None  # noqa: SLF001
    sensors._record_sample(_reading(1.0, 2.2, math.pi / 2), 10.1)  # noqa: SLF001
    sensors._record_sample(_reading(1.0, 2.4, math.pi / 2 + 0.2), 10.2)  # noqa: SLF001

    motion, when, span = sensors.odom_motion_since_taken()
    # 0.4 m straight ahead in the body frame, and a 0.2 rad turn.
    assert (motion.x, motion.y, motion.theta) == pytest.approx((0.4, 0.0, 0.2))
    assert when == 10.2 and span == pytest.approx(0.2)

    # Halfway between the last two readings.
    motion, when, _span = sensors.odom_motion_since_taken(10.15)
    assert motion.x == pytest.approx(0.3, abs=1e-6)
    assert motion.theta == pytest.approx(0.1)
    assert when == 10.15
    assert sensors.odom_motion_since_taken(9.0) is None


class _FakeSensors:
    def __init__(self):
        self.ahead = None

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        return None

    def get_odom(self):
        return None

    def odom_motion_since_taken(self, t=None):
        return self.ahead


def _engine(tmp_path, sensors):
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    return BuiltinSlamEngine(cfg, sensors, MapStore(str(tmp_path)), rate_hz=5.0)  # type: ignore[arg-type]


def test_navigation_s_pose_moves_with_odometry_between_slam_turns(tmp_path):
    sensors = _FakeSensors()
    engine = _engine(tmp_path, sensors)
    engine._pose = conv.Pose2D(2.0, 1.0, math.pi / 2)  # noqa: SLF001
    assert engine.get_pose_now() == engine.get_pose()

    # 0.5 m ahead and a 0.3 rad left turn since the turn's reading.
    now = time.monotonic()
    sensors.ahead = (conv.Pose2D(0.5, 0.0, 0.3), now - 0.05, 0.8)
    pose = engine.get_pose_now()
    assert (pose.x, pose.y, pose.theta) == pytest.approx((2.0, 1.5, math.pi / 2 + 0.3))
    assert engine.get_pose() == conv.Pose2D(2.0, 1.0, math.pi / 2)  # SLAM's own
    assert engine.pose_now_age_s() == pytest.approx(0.05, abs=0.02)

    # A jump odometry cannot have made, or too long ago: SLAM's pose as it is.
    sensors.ahead = (conv.Pose2D(3.0, 0.0, 0.0), now, 0.5)
    assert engine.get_pose_now() == engine.get_pose()
    sensors.ahead = (conv.Pose2D(0.5, 0.0, 0.0), now, 4.0)
    assert engine.get_pose_now() == engine.get_pose()


def test_a_frame_captured_after_slam_s_last_turn_is_placed_by_odometry(tmp_path):
    sensors = _FakeSensors()
    engine = _engine(tmp_path, sensors)
    engine._pose = conv.Pose2D(0.0, 0.0, 0.0)  # noqa: SLF001
    engine._odom_hist.append((100.0, conv.Pose2D(0.0, 0.0, 0.0)))  # noqa: SLF001
    sensors.ahead = (conv.Pose2D(0.2, 0.0, 0.0), 100.4, 0.4)
    at = engine.get_pose_now_at(100.4)
    assert (at.x, at.y) == pytest.approx((0.2, 0.0))
    # Up to the last turn, the history answers as before.
    assert engine.get_pose_now_at(100.0) == conv.Pose2D(0.0, 0.0, 0.0)


def test_the_pose_age_falls_back_to_slam_s_last_turn(tmp_path):
    engine = _engine(tmp_path, _FakeSensors())
    assert engine.pose_now_age_s() is None
    engine._turn_done_at = time.monotonic() - 1.5  # noqa: SLF001
    assert engine.pose_now_age_s() == pytest.approx(1.5, abs=0.05)


def test_nav_slows_down_and_stops_on_a_stale_pose():
    from src.nav.io.viam_io import ViamWorldIO

    age = {"s": 0.1}
    logs = []
    world = ViamWorldIO(
        slam=MagicMock(),
        base=MagicMock(),
        loop=MagicMock(),
        pose_age_provider=lambda: age["s"],
        logger=logs.append,
    )
    world._drive_refresh_s = 0.0  # noqa: SLF001 - issue every command
    sent = []
    world._schedule_drive = lambda _coro, intent, wait_s: sent.append(intent)  # noqa: SLF001

    def _sent(vx, vth):
        world.set_velocity(vx, 0.0, vth)
        drive = sent[-1]
        return drive["body_vx_mps"], drive["body_vtheta_rad_s"], drive

    vx, vth, drive = _sent(0.3, 0.6)
    assert (vx, vth) == pytest.approx((0.3, 0.6))
    assert drive["pose_age_s"] == pytest.approx(0.1)
    age["s"] = 0.75
    vx, vth, drive = _sent(0.3, 0.6)
    assert (vx, vth) == pytest.approx((0.15, 0.3))
    assert drive["stale_pose_scale"] == pytest.approx(0.5)
    age["s"] = 1.2
    vx, vth, _drive = _sent(0.3, 0.6)
    assert (vx, vth) == (0.0, 0.0)
    assert len([m for m in logs if "old; slowing down" in m]) == 1
    age["s"] = 0.05
    vx, vth, _drive = _sent(0.3, 0.6)
    assert (vx, vth) == pytest.approx((0.3, 0.6))
