"""Lidar odometry: each frame registered in 3D against a rolling map of planes.

IILABS 3D (Livox Mid-360 on a mecanum robot, motion-capture ground truth,
2026-12-11): SLAM followed wheel odometry that slipped, and mapping ended
25-35 cm off on two runs. Registering each frame against a map of planes held
the pose within 1.3-2.4 cm on level floor with no loop closure, with wheel
odometry as the guess or with none.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.slam_builtin import plane_odom
from src.slam_builtin.plane_odom import PlaneOdometry

ROOM = (10.0, 7.0, 2.4)  # x, y, height of a room with its corner at the origin


def _room_cloud(
    pose: conv.Pose2D, rng, *, n: int = 6000, clutter: int = 0
) -> np.ndarray:
    """What a 3D lidar at ``pose`` returns from the room's four walls, in base_link."""
    lx, ly, h = ROOM
    side = rng.integers(0, 4, n)
    along = rng.uniform(0.0, 1.0, n)
    x = np.where(
        side == 0,
        along * lx,
        np.where(side == 1, lx, np.where(side == 2, along * lx, 0.0)),
    )
    y = np.where(
        side == 0,
        0.0,
        np.where(side == 1, along * ly, np.where(side == 2, ly, along * ly)),
    )
    z = rng.uniform(0.15, 2.0, n)
    pts = np.column_stack([x, y, z]) + rng.normal(0.0, 0.01, (n, 3))
    if clutter:
        # Returns that belong to nothing flat: a cloud of points in the room.
        junk = np.column_stack(
            [
                rng.uniform(1, lx - 1, clutter),
                rng.uniform(1, ly - 1, clutter),
                rng.uniform(0.15, 2.0, clutter),
            ]
        )
        pts = np.vstack([pts, junk])
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    dx, dy = pts[:, 0] - pose.x, pts[:, 1] - pose.y
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy, pts[:, 2]])


def _path(steps: int = 120):
    """A loop around the room's middle, turning as it goes."""
    out = []
    for i in range(steps):
        a = 2.0 * math.pi * i / steps
        out.append(
            conv.Pose2D(
                5.0 + 2.5 * math.cos(a), 3.5 + 1.5 * math.sin(a), a + math.pi / 2
            )
        )
    return out


def _motion(a: conv.Pose2D, b: conv.Pose2D) -> conv.Pose2D:
    return conv.compose_poses(conv.invert_pose(a), b)


def _run(path, *, guess_scale: Optional[float], seed: int = 0, clutter: int = 0):
    """Final position and heading error of the chain against ``path``."""
    rng = np.random.default_rng(seed)
    odo = PlaneOdometry(z_min=0.0, z_max=2.4)
    odo.set_pose(path[0])
    for i, pose in enumerate(path):
        guess = None
        if i and guess_scale is not None:
            true = _motion(path[i - 1], pose)
            guess = conv.Pose2D(
                true.x * guess_scale, true.y * guess_scale, true.theta * guess_scale
            )
        odo.step(_room_cloud(pose, rng, clutter=clutter), guess)
    end = path[-1]
    return (
        math.hypot(odo.pose[0] - end.x, odo.pose[1] - end.y),
        abs(conv.normalize_angle(float(odo.pose[2]) - end.theta)),
        odo,
    )


def test_the_chain_follows_the_robot_with_its_odometry_as_the_guess():
    pos, yaw, odo = _run(_path(), guess_scale=1.0)
    assert pos < 0.03 and yaw < math.radians(0.5)
    assert odo.held == 0 and odo.last_matched > 100


def test_wheels_that_report_a_third_too_little_do_not_carry_the_pose_off():
    # Slip: the wheels' own sum over this path ends well over a meter short.
    pos, yaw, _odo = _run(_path(), guess_scale=0.7)
    assert pos < 0.05 and yaw < math.radians(1.0)


def test_it_needs_no_odometry_at_all():
    pos, yaw, _odo = _run(_path(), guess_scale=None)
    assert pos < 0.05 and yaw < math.radians(1.0)


def test_returns_that_lie_on_nothing_flat_do_not_pull_the_pose():
    pos, yaw, _odo = _run(_path(), guess_scale=1.0, clutter=3000)
    assert pos < 0.04 and yaw < math.radians(0.7)


def test_with_nothing_to_match_the_guess_stands():
    odo = PlaneOdometry(z_min=0.0, z_max=2.4)
    rng = np.random.default_rng(0)
    for _ in range(6):
        # Scattered points: no voxel holds a plane.
        junk = np.column_stack(
            [
                rng.uniform(-8, 8, 4000),
                rng.uniform(-8, 8, 4000),
                rng.uniform(0.1, 2.0, 4000),
            ]
        )
        step = odo.step(junk, conv.Pose2D(0.1, 0.0, 0.02))
    assert step.held and step.matched == 0
    assert step.motion.x == pytest.approx(0.1) and step.motion.theta == pytest.approx(
        0.02
    )


def test_the_map_window_follows_the_robot_and_forgets_what_it_left():
    # A corridor 60 m long: farther than the window reaches.
    rng = np.random.default_rng(0)
    odo = PlaneOdometry(z_min=0.0, z_max=2.4)

    def corridor(x: float) -> np.ndarray:
        n = 5000
        wx = rng.uniform(x - 12, x + 12, n)
        wy = np.where(rng.integers(0, 2, n) == 0, -1.5, 1.5)
        # Doorframes every 3 m fix the position along the corridor.
        posts = rng.uniform(x - 12, x + 12, 1500)
        posts = np.round(posts / 3.0) * 3.0
        px = np.concatenate([wx, posts])
        py = np.concatenate([wy, rng.uniform(1.2, 1.5, 1500)])
        pz = rng.uniform(0.15, 2.0, len(px))
        return np.column_stack([px - x, py, pz]) + rng.normal(0, 0.01, (len(px), 3))

    x = 0.0
    for _ in range(600):
        odo.step(corridor(x), conv.Pose2D(0.1, 0.0, 0.0))
        x += 0.1
    assert abs(odo.pose[0] - (x - 0.1)) < 0.10 and abs(odo.pose[1]) < 0.03
    # Planes are kept only around the robot, not for all 60 m.
    assert odo.planes() < 2 * (2 * plane_odom.REACH_M / plane_odom.VOXEL_M) * 6 * 2


def test_a_tilted_robot_s_frame_is_leveled_first():
    path = _path(60)
    rng = np.random.default_rng(0)
    pitch = math.radians(12.0)

    def tilted(pose):
        level = _room_cloud(pose, rng)
        # What the lidar reports when the robot is pitched: the inverse of leveling.
        cp, sp = math.cos(-pitch), math.sin(-pitch)
        return np.column_stack(
            [
                cp * level[:, 0] + sp * level[:, 2],
                level[:, 1],
                -sp * level[:, 0] + cp * level[:, 2],
            ]
        )

    with_tilt = PlaneOdometry(z_min=-1.5, z_max=4.0)
    without = PlaneOdometry(z_min=-1.5, z_max=4.0)
    for odo in (with_tilt, without):
        odo.set_pose(path[0])
    for i, pose in enumerate(path):
        guess = _motion(path[i - 1], pose) if i else None
        cloud = tilted(pose)
        with_tilt.step(cloud, guess, tilt=(0.0, pitch))
        without.step(cloud, None)
    end = path[-1]
    assert math.hypot(with_tilt.pose[0] - end.x, with_tilt.pose[1] - end.y) < 0.03


def test_a_2d_lidar_is_the_one_layer_case():
    path = _path()
    rng = np.random.default_rng(0)
    odo = PlaneOdometry(flat=True)
    odo.set_pose(path[0])
    for i, pose in enumerate(path):
        cloud = _room_cloud(pose, rng, n=1000)[:, :2]
        odo.step(cloud, _motion(path[i - 1], pose) if i else None)
    end = path[-1]
    assert math.hypot(odo.pose[0] - end.x, odo.pose[1] - end.y) < 0.03


# -- as SLAM's odometry -------------------------------------------------------


class _Scan:
    def __init__(self, cloud):
        self.cloud_xyz = cloud

    def to_points(self):
        return self.cloud_xyz[:, :2]


class _Robot:
    """Sensors of a robot driving ``path`` whose wheels report ``scale`` of its motion."""

    def __init__(self, path, *, scale: float = 1.0, three_d: bool = True):
        self.path, self.scale, self.three_d = path, scale, three_d
        self.i = 0
        self.rng = np.random.default_rng(0)
        self.wheel = conv.Pose2D(0.0, 0.0, 0.0)
        self.extra = "passed through"

    def advance(self):
        true = _motion(self.path[self.i], self.path[self.i + 1])
        self.wheel = conv.compose_poses(
            self.wheel,
            conv.Pose2D(
                true.x * self.scale, true.y * self.scale, true.theta * self.scale
            ),
        )
        self.i += 1

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        cloud = _room_cloud(
            self.path[self.i], self.rng, n=6000 if self.three_d else 800
        )
        if not self.three_d:
            cloud[:, 2] = 0.3
        return _Scan(cloud)

    def get_odom(self):
        return conv.OdomReading(
            0.1, 0.0, 0.0, pose=self.wheel, heading_rad=1.0, yaw_integrated=5.0
        )


def _drive(robot, sensors):
    """Poses SLAM would chain from ``sensors``' odometry, starting at the true first pose."""
    pose, last = robot.path[0], None
    for _ in range(len(robot.path) - 1):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        odom = sensors.get_odom()
        if last is not None:
            pose = conv.compose_poses(pose, _motion(last, odom.pose))
        last = odom.pose
        robot.advance()
    return pose, odom


def _wrapped(robot, mode="auto"):
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidars": [{"name": "l", "z_min": 0.0, "z_max": 2.4}],
            "plane_odometry": mode,
        }
    )
    return plane_odom.wrap_sensors(robot, cfg)


def test_slam_s_odometry_is_the_lidar_s_when_the_wheels_slip():
    path = _path()
    robot = _Robot(path, scale=0.7)
    pose, odom = _drive(robot, _wrapped(robot))
    end = path[-2]
    assert math.hypot(pose.x - end.x, pose.y - end.y) < 0.06
    # The wheels alone end far off.
    plain = _Robot(path, scale=0.7)
    off, _ = _drive(plain, plain)
    assert math.hypot(off.x - end.x, off.y - end.y) > 0.5
    # The twist is still the robot's own; hints about its own heading are dropped.
    assert odom.vx == 0.1 and odom.heading_rad is None and odom.yaw_integrated is None


def test_the_pose_does_not_jump_when_lidar_odometry_takes_over():
    path = _path()
    robot = _Robot(path)
    sensors = _wrapped(robot)
    sensors.get_scan(max_age_s=0.75, fresh=True)
    first = sensors.get_odom()
    assert (first.pose.x, first.pose.y, first.pose.theta) == pytest.approx(
        (0.0, 0.0, 0.0)
    )


def test_a_2d_lidar_is_left_alone_unless_asked_for():
    path = _path()
    robot = _Robot(path, scale=0.7, three_d=False)
    sensors = _wrapped(robot)
    _pose, odom = _drive(robot, sensors)
    assert odom.heading_rad == 1.0 and not sensors.status()["active"]
    robot = _Robot(path, scale=0.7, three_d=False)
    sensors = _wrapped(robot, mode="on")
    pose, _odom = _drive(robot, sensors)
    assert sensors.status()["active"]
    assert math.hypot(pose.x - path[-2].x, pose.y - path[-2].y) < 0.06


def test_off_leaves_the_sensors_as_they_are_and_other_calls_pass_through():
    robot = _Robot(_path())
    assert _wrapped(robot, mode="off") is robot
    assert _wrapped(robot).extra == "passed through"
    with pytest.raises(ValueError, match="plane_odometry"):
        SlamConfig.from_dict(
            {"base": "b", "lidars": [{"name": "l"}], "plane_odometry": "sometimes"}
        )


def test_between_frames_the_robot_s_own_motion_carries_on():
    path = _path()
    robot = _Robot(path)
    sensors = _wrapped(robot)
    for _ in range(10):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        before = sensors.get_odom()
        robot.advance()
    # No new scan: the wheels' motion since the last frame is added.
    true = _motion(path[robot.i - 1], path[robot.i])
    robot.wheel = conv.compose_poses(robot.wheel, true)
    sensors._pending = None  # noqa: SLF001
    sensors._inner = type(
        "Held", (), {"get_odom": robot.get_odom, "get_scan": lambda *a, **k: None}
    )()  # noqa: SLF001
    after = sensors.get_odom()
    moved = _motion(before.pose, after.pose)
    assert math.hypot(moved.x, moved.y) > 0.5 * math.hypot(true.x, true.y)


# -- the robot's lean ---------------------------------------------------------


def test_a_reading_with_an_orientation_carries_the_lean():
    q = {
        "x": 0.0,
        "y": math.sin(math.radians(10.0) / 2),
        "z": 0.0,
        "w": math.cos(math.radians(10.0) / 2),
    }
    lean = conv.parse_odom_from_readings({"orientation": q})
    assert lean.roll == pytest.approx(0.0, abs=1e-9)
    assert lean.pitch == pytest.approx(math.radians(10.0))
    # A yaw alone says nothing about the lean.
    flat = conv.parse_odom_from_readings({"orientation": {"yaw": 0.4}})
    assert flat.roll is None and flat.pitch is None


def test_the_lean_turns_with_the_sensor_s_mount():
    reading = conv.OdomReading(0.0, 0.0, 0.0, roll=0.0, pitch=0.2)
    turned = conv.apply_sensor_mount_yaw(reading, math.pi / 2)
    assert turned.roll == pytest.approx(-0.2) and turned.pitch == pytest.approx(
        0.0, abs=1e-9
    )


def _lean_of(sensors, roll_deg, pitch_deg):
    reading = conv.OdomReading(
        0.0, 0.0, 0.0, roll=math.radians(roll_deg), pitch=math.radians(pitch_deg)
    )
    return sensors._lean(reading)  # noqa: SLF001


def test_a_sensor_bolted_on_at_an_angle_is_not_a_slope():
    sensors = _wrapped(_Robot(_path()))
    # 2 degrees of mount tilt, the same on every reading: level floor.
    assert _lean_of(sensors, 0.0, 2.0) is None
    assert _lean_of(sensors, 0.1, 2.3) is None
    # Then a ramp: 10 degrees more.
    roll, pitch = _lean_of(sensors, 0.0, 12.0)
    assert math.degrees(pitch) == pytest.approx(10.0, abs=0.2) and abs(roll) < 0.01
    # Back on the floor.
    assert _lean_of(sensors, 0.0, 2.2) is None


def test_a_start_on_a_ramp_reads_as_a_ramp():
    sensors = _wrapped(_Robot(_path()))
    _roll, pitch = _lean_of(sensors, 0.0, 9.0)
    assert math.degrees(pitch) == pytest.approx(9.0)
    assert _lean_of(sensors, 0.0, 0.3) is None


def test_no_orientation_no_lean():
    sensors = _wrapped(_Robot(_path()))
    assert sensors._lean(conv.OdomReading(0.0, 0.0, 0.0)) is None  # noqa: SLF001
    assert sensors._lean(None) is None  # noqa: SLF001
