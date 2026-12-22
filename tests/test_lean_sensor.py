"""Leveling 3D clouds by a separate IMU's gravity (``lean_sensor``).

AgiBot X2 (2026-12-14, standing still): the floor in the chest lidar's cloud
was tilted 4.8 degrees, the lidar's own IMU said 4.85, and the torso IMU,
whose orientation the leg odometry also reports, said 3.1. Leveled by the
torso, the floor 4-8 m ahead sat at 0.19 m, inside the 0.15-1.8 m band, and
the map filled with floor speckle; leveled by the lidar's IMU, at 0.05 m.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.odom.tilt import GravityTilt, lean_from_up

pytest.importorskip("viam")

from viam.proto.common import Pose, PoseInFrame, Transform  # noqa: E402
from viam.proto.robot import FrameSystemConfig  # noqa: E402

G = 9.80665
# The live X2's lidar IMU: specific force in its own axes, standing still.
X2_LIDAR_IMU = (9.792285919189453, -0.0670376569032669, 0.7374141812324524)
# The lidar mount configured on the X2 (the frame system's standing pose).
X2_MOUNT = {
    "x": 0.0984,
    "y": 0.0012,
    "z": 0.9822,
    "theta": -0.0114,
    "pitch": -0.0232,
    "roll": -1.5837,
}


def _frame(name, parent, **pose):
    return FrameSystemConfig(
        frame=Transform(
            reference_frame=name,
            pose_in_observer_frame=PoseInFrame(
                reference_frame=parent, pose=Pose(**pose)
            ),
        )
    )


# The X2's frame system as the robot served it (imu-lidar on lidar on waist).
X2_FRAMES = [
    _frame(
        "imu-lidar",
        "lidar",
        x=-11.23,
        y=4.25,
        z=15.74,
        o_x=-0.9999821745472259,
        o_y=-0.005946238606907852,
        o_z=0.0005411415995677769,
        theta=90.15684172232596,
    ),
    _frame("lidar", "waist", x=102.6, z=181.6, o_y=1.0, theta=-90),
    _frame("waist", "base", z=640, o_z=1, theta=90),
]


def _x2_cfg(mount=X2_MOUNT, **extra):
    from src.viam_frames import apply_framesystem_to_slam_cfg

    raw = {
        "base": "base",
        "movement_sensor": "leg-odometry",
        "lean_sensor": "imu-lidar",
        "lidars": [{"name": "lidar", "mount": dict(mount)}],
        **extra,
    }
    cfg = SlamConfig.from_dict(raw)
    cfg, _notes = apply_framesystem_to_slam_cfg(cfg, X2_FRAMES, raw_attrs=raw)
    return cfg


def test_the_lean_turns_up_straight_up_the_way_leveling_does():
    rng = np.random.default_rng(0)
    for _ in range(50):
        up = np.array([*rng.normal(0, 0.15, 2), 1.0])
        up /= np.linalg.norm(up)
        roll, pitch = lean_from_up(up)
        out = conv.level_points(up[None, :], roll, pitch)[0]
        np.testing.assert_allclose(out, [0.0, 0.0, 1.0], atol=1e-12)


def test_a_still_imu_gives_its_tilt_and_a_jolt_barely_moves_it():
    tilt = GravityTilt(np.eye(3))
    pitch = math.radians(5.0)
    # Nose down 5 degrees: gravity (up) leans back in the body.
    up = G * np.array([-math.sin(pitch), 0.0, math.cos(pitch)])
    lean = tilt.update(up, [0.0, 0.0, 0.0], 0.0)
    assert math.degrees(lean[1]) == pytest.approx(5.0, abs=1e-9)
    # A step forward: 3 m/s^2 for 0.2 s read alone would say 17 degrees.
    t = 0.0
    for _ in range(10):
        t += 0.02
        lean = tilt.update(up + np.array([3.0, 0.0, 0.0]), [0.0, 0.0, 0.0], t)
    assert abs(math.degrees(lean[1]) - 5.0) < 3.5
    # Then still again: back to the tilt within a few seconds.
    for _ in range(250):
        t += 0.02
        lean = tilt.update(up, [0.0, 0.0, 0.0], t)
    assert math.degrees(lean[1]) == pytest.approx(5.0, abs=0.05)


def test_the_gyro_carries_a_real_tilt_change_at_once():
    tilt = GravityTilt(np.eye(3))
    tilt.update([0.0, 0.0, G], [0.0, 0.0, 0.0], 0.0)
    # Pitching nose down at 10 deg/s for 0.5 s (about +y), the accelerometer
    # lagging behind as the filter expects it might while walking.
    rate = math.radians(10.0)
    t = 0.0
    for _ in range(25):
        t += 0.02
        lean = tilt.update([0.0, 0.0, G], [0.0, rate, 0.0], t)
    # The gyro says 5 degrees, the accelerometer alone 0; over 0.5 s the
    # accelerometer may pull back only a little of it.
    assert 3.5 < math.degrees(lean[1]) <= 5.0


def test_an_unusable_first_reading_gives_no_lean():
    tilt = GravityTilt(np.eye(3))
    assert tilt.update([0.0, 0.0, 0.0], None, 0.0) is None
    assert tilt.lean() is None


def test_the_x2_lidar_imu_is_placed_through_the_lidar_mount():
    cfg = _x2_cfg()
    assert cfg.lean_sensor == "imu-lidar"
    assert cfg.lean_sensor_mount is not None
    tilt = GravityTilt(conv._mount_rotation(*cfg.lean_sensor_mount))  # noqa: SLF001
    roll, pitch = tilt.update(X2_LIDAR_IMU, None, 0.0)
    # Through this mount the floor in the cloud reads about 5.3 degrees too.
    assert math.degrees(pitch) == pytest.approx(5.29, abs=0.05)
    assert abs(math.degrees(roll)) < 1.0
    assert "imu-lidar" in cfg.required_dependencies()


@pytest.mark.parametrize("error_deg", [-2.0, 0.0, 1.5])
def test_a_floor_leveled_by_the_lidars_own_imu_is_flat_whatever_the_mount_error(
    error_deg,
):
    """The lean sensor rides with the lidar, so a wrong mount pitch cancels."""
    true_mount = dict(X2_MOUNT)
    # A floor 0.98 m below the lidar, seen by a robot leaning 5 degrees.
    lean = math.radians(5.0)
    xs, ys = np.meshgrid(np.linspace(1.0, 7.0, 40), np.linspace(-2.0, 2.0, 20))
    floor_world = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    # World -> leaning base_link -> lidar (inverse of the true mount).
    base = conv.level_points(floor_world, 0.0, -lean)
    R = conv._mount_rotation(  # noqa: SLF001
        true_mount["theta"], true_mount["pitch"], true_mount["roll"]
    )
    t = np.array([true_mount["x"], true_mount["y"], true_mount["z"]])
    lidar_pts = (base - t) @ R
    # The lean sensor's reading: up, in base, through the true mount.
    imu_rot = conv._mount_rotation(*_x2_cfg().lean_sensor_mount)  # noqa: SLF001
    up_base = conv.level_points(np.array([[0.0, 0.0, G]]), 0.0, -lean)[0]
    accel = imu_rot.T @ up_base
    # SLAM is configured with a mount that is off in pitch.
    wrong = dict(true_mount, pitch=true_mount["pitch"] + math.radians(error_deg))
    cfg = _x2_cfg(mount=wrong)
    roll, pitch = GravityTilt(
        conv._mount_rotation(*cfg.lean_sensor_mount)  # noqa: SLF001
    ).update(accel, None, 0.0)
    placed = conv.prepare_lidar_point_cloud(
        lidar_pts, z_min=-5, z_max=5, level=(roll, pitch), **wrong
    )
    A = np.column_stack([placed[:, 0], placed[:, 1], np.ones(len(placed))])
    slope, *_ = np.linalg.lstsq(A, placed[:, 2], rcond=None)
    assert math.degrees(math.atan(math.hypot(slope[0], slope[1]))) < 0.05


def test_lean_sensor_mount_can_be_set_in_config():
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidar": "f",
            "lean_sensor": "imu",
            "lean_sensor_mount": {"theta": 0.1, "pitch": 0.2, "roll": 0.3},
        }
    )
    assert cfg.lean_sensor_mount == (0.1, 0.2, 0.3)
    with pytest.raises(ValueError, match="lean_sensor_mount"):
        SlamConfig.from_dict(
            {"base": "b", "lidar": "f", "lean_sensor": "imu", "lean_sensor_mount": 3}
        )
    assert SlamConfig.from_dict({"base": "b", "lidar": "f"}).lean_sensor is None


class _Vec:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _LeanImu:
    def __init__(self, accel, fail=False):
        self.accel, self.fail, self.reads = accel, fail, 0

    async def get_linear_acceleration(self, **_kw):
        self.reads += 1
        if self.fail:
            raise RuntimeError("imu offline")
        return _Vec(*self.accel)

    async def get_angular_velocity(self, **_kw):
        return _Vec(0.0, 0.0, 0.0)


class _Odom:
    """Leg odometry whose orientation (another body's) must not be used."""

    async def read(self):
        return conv.OdomReading(0.0, 0.0, 0.0, roll=0.0, pitch=math.radians(3.1))

    def want_lean(self):
        raise AssertionError("the odometry's orientation is not wanted")


def _run_sampler(imu):
    from src.slam_builtin.io_sensors import BuiltinSensors

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    cfg = _x2_cfg(odom_sample_hz=50.0)
    sensors = BuiltinSensors(
        cfg=cfg,
        cameras={},
        movement_sensor=object(),
        heading_sensor=None,
        shm_lidar=None,
        loop=loop,
        odom_reader=_Odom(),
        lean_sensor=imu,
    )
    try:
        sensors.get_odom()  # starts the sampler
        time.sleep(0.4)
        sensors._ask_for_lean()  # noqa: SLF001 - a 3D cloud came in
        return sensors.lean_now(), sensors.lean_debug()
    finally:
        sensors.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_slam_levels_by_the_lean_sensor_not_the_odometry():
    imu = _LeanImu(X2_LIDAR_IMU)
    lean, debug = _run_sampler(imu)
    assert imu.reads >= 5
    assert lean is not None
    assert math.degrees(lean[1]) == pytest.approx(5.29, abs=0.05)
    assert debug["source"] == "imu-lidar" and debug["leveling"] is True
    assert debug["pitch_deg"] == pytest.approx(5.29, abs=0.05)
    assert debug["failures"] == 0 and debug["reads"] >= 5


def test_a_failing_lean_sensor_levels_nothing_rather_than_by_the_odometry():
    lean, debug = _run_sampler(_LeanImu(X2_LIDAR_IMU, fail=True))
    assert lean is None
    assert debug["failures"] >= 5 and "pitch_deg" not in debug
