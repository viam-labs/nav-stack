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
from src.nav.stores.maps import MapStore
from src.slam_builtin import plane_odom
from src.slam_builtin.engine import BuiltinSlamEngine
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


_NOW = [1000.0]
TICK_S = 0.1


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    """A clock the robots below advance by ``TICK_S`` on every scan."""
    _NOW[0] = 1000.0
    monkeypatch.setattr(plane_odom.time, "monotonic", lambda: _NOW[0])


class _Robot:
    """Sensors of a robot driving ``path`` whose wheels report ``scale`` of its motion.

    ``bias(i)`` is what the wheels add to step ``i`` on top (x, y, turn) and
    ``lean`` the roll and pitch its orientation sensor reports.
    """

    def __init__(
        self,
        path,
        *,
        scale: float = 1.0,
        three_d: bool = True,
        bias=None,
        lean=None,
        poses: bool = True,
        heading: Optional[str] = "wheels",
    ):
        self.path, self.scale, self.three_d = path, scale, three_d
        self.bias, self.lean, self.poses, self.heading = bias, lean, poses, heading
        self.i = 0
        self.rng = np.random.default_rng(0)
        self.wheel = conv.Pose2D(0.0, 0.0, 0.0)
        self.extra = "passed through"
        self.last = None

    def advance(self):
        true = _motion(self.path[self.i], self.path[self.i + 1])
        extra = self.bias(self.i) if self.bias else (0.0, 0.0, 0.0)
        self.wheel = conv.compose_poses(
            self.wheel,
            conv.Pose2D(
                true.x * self.scale + extra[0],
                true.y * self.scale + extra[1],
                true.theta * self.scale + extra[2],
            ),
        )
        self.i += 1

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        _NOW[0] += TICK_S
        cloud = _room_cloud(
            self.path[self.i], self.rng, n=6000 if self.three_d else 800
        )
        if not self.three_d:
            cloud[:, 2] = 0.3
        return _Scan(cloud)

    def get_odom(self):
        # A heading sensor reads in its own frame: the wheels' heading, or the true one.
        heading = {
            "wheels": self.wheel.theta + 1.0,
            "true": self.path[self.i].theta + 1.0,
            None: None,
        }[self.heading]
        self.last = conv.OdomReading(
            0.1,
            0.0,
            0.0,
            pose=self.wheel if self.poses else None,
            heading_rad=heading,
            yaw_integrated=5.0,
            roll=None if self.lean is None else self.lean[0],
            pitch=None if self.lean is None else self.lean[1],
        )
        return self.last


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
    # The twist and the gyro's sum are still the robot's own; its heading is dropped.
    assert odom.vx == 0.1 and odom.heading_rad is None and odom.yaw_integrated == 5.0


def test_velocities_alone_are_read_along_the_robot_s_forward_axis():
    # No pose from the odometry, Viam's axes (Y forward, X right): 0.4 m/s ahead.
    class Twists:
        def get_scan(self, *a, **k):
            _NOW[0] += TICK_S
            return None

        def get_odom(self):
            return conv.OdomReading(0.0, 0.4, 0.0)

    sensors = _wrapped(Twists())
    for _ in range(11):
        sensors.get_scan()
        sensors.get_odom()
    assert sensors._own == pytest.approx([0.4, 0.0, 0.0], abs=1e-9)  # noqa: SLF001


def test_the_pose_does_not_jump_when_lidar_odometry_takes_over():
    path = _path()
    robot = _Robot(path)
    sensors = _wrapped(robot)
    sensors.get_scan(max_age_s=0.75, fresh=True)
    first = sensors.get_odom()
    assert (first.pose.x, first.pose.y, first.pose.theta) == pytest.approx(
        (0.0, 0.0, 0.0)
    )


def test_on_registers_a_2d_lidar_all_the_time():
    path = _path()
    robot = _Robot(path, scale=0.7, three_d=False)
    sensors = _wrapped(robot, mode="on")
    pose, _odom = _drive(robot, sensors)
    assert sensors.status()["active"] and not sensors.status()["watching"]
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


def test_a_frame_that_cannot_be_registered_leaves_slam_its_odometry(monkeypatch):
    path = _path()
    robot = _Robot(path)
    said = []
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidars": [{"name": "l", "z_min": 0.0, "z_max": 2.4}]}
    )
    sensors = plane_odom.wrap_sensors(robot, cfg, log=said.append)
    for _ in range(20):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        before = sensors.get_odom()
        robot.advance()
    assert sensors.status()["active"] and sensors.status()["error"] is None
    calls = []

    def broken(self, *args, **kwargs):
        calls.append(1)
        self.pose = self.pose + 5.0  # half done when it fails
        raise FloatingPointError("no solution")

    monkeypatch.setattr(plane_odom.PlaneOdometry, "step", broken)
    poses = [before.pose]
    for _ in range(10):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        poses.append(sensors.get_odom().pose)
        robot.advance()
    # One failure ends it: no frame is tried again, and it says why once.
    assert len(calls) == 1
    assert sensors.status()["error"] == "FloatingPointError: no solution"
    assert sum("stopped after an error" in line for line in said) == 1
    # Nothing jumps: from the last registered pose on, each step handed on is
    # the wheels' own (these wheels are true), the failed frame's included.
    for i, (a, b) in enumerate(zip(poses, poses[1:])):
        moved, wheels = _motion(a, b), _motion(path[19 + i], path[20 + i])
        assert (moved.x, moved.y, moved.theta) == pytest.approx(
            (wheels.x, wheels.y, wheels.theta), abs=1e-6
        )


def test_a_first_frame_that_cannot_be_registered_changes_nothing(monkeypatch):
    def broken(self, *args, **kwargs):
        raise ValueError("bad frame")

    monkeypatch.setattr(plane_odom.PlaneOdometry, "step", broken)
    for three_d in (True, False):
        robot = _Robot(_path(), three_d=three_d)
        sensors = _wrapped(robot)
        for _ in range(5):
            sensors.get_scan(max_age_s=0.75, fresh=True)
            handed = sensors.get_odom()
            assert handed is robot.last
            robot.advance()
        status = sensors.status()
        assert status["error"] == "ValueError: bad frame"
        assert not status["active"] and not status["slip"]


class _Gappy(_Robot):
    """A robot whose odometry hands on nothing new on some turns, as SLAM's sensors do.

    Odometry readings carry the time they were taken (``odom_taken_at``);
    on a turn in ``gaps`` the reader has no new one.
    """

    def __init__(self, path, gaps, **kw):
        super().__init__(path, **kw)
        self.gaps, self.taken_at, self.turns = set(gaps), None, 0

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        self.turns += 1
        return super().get_scan(max_age_s, fresh=fresh)

    def get_odom(self):
        if self.turns - 1 in self.gaps:
            return None
        self.taken_at = _NOW[0]
        return super().get_odom()

    def odom_taken_at(self):
        return self.taken_at


def _spin(steps: int, rate: float = 0.6):
    """Turning in place in the room's middle at ``rate`` rad/s, one step a turn."""
    return [conv.Pose2D(5.0, 3.5, rate * TICK_S * i) for i in range(steps)]


def test_a_turn_without_a_new_reading_hands_on_nothing():
    path = _spin(40)
    robot = _Gappy(path, gaps={20, 21, 22, 23})
    sensors = _wrapped(robot)
    for i in range(len(path) - 1):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        handed = sensors.get_odom()
        if i in robot.gaps:
            assert handed is None
        else:
            # The frames that came meanwhile wait for a reading to go with.
            assert handed is not None and handed.pose is not None
            assert handed.yaw_integrated == 5.0
        robot.advance()


def test_slam_keeps_a_turn_made_while_odometry_was_quiet(tmp_path):
    # G2-Genie, 2026-12-14: turning in place at 0.6 rad/s, odometry readings
    # stopped for a few of SLAM's turns while lidar frames kept coming. A
    # reading made up for those turns carried the last real reading's time and
    # no turn rate, so SLAM took the turn since for a jump (12-15 deg) and
    # dropped it. SLAM is run here as its loop runs it, without scan matching.
    path = _spin(60)
    robot = _Gappy(path, gaps={15, 16, 17, 18, 19, 30, 31, 32, 33, 34, 35})
    said = []
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "maps_dir": str(tmp_path),
            "lidars": [{"name": "l", "z_min": 0.0, "z_max": 2.4}],
        }
    )
    engine = BuiltinSlamEngine(
        cfg,
        robot,
        MapStore(str(tmp_path)),
        logger=said.append,  # type: ignore[arg-type]
    )
    engine._pose = path[0]  # noqa: SLF001
    sensors = engine._sensors  # noqa: SLF001
    last = path[0]
    for i in range(len(path) - 1):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        odom = sensors.get_odom()
        odom_at = engine._odom_taken_at() if odom is not None else None  # noqa: SLF001
        engine._pose = engine._predict(odom, _NOW[0] if odom_at is None else odom_at)  # noqa: SLF001
        if odom is not None:
            last = path[i]
            off = conv.normalize_angle(engine._pose.theta - last.theta)  # noqa: SLF001
            assert abs(math.degrees(off)) < 1.0, (i, math.degrees(off))
        robot.advance()
    assert not [line for line in said if "rejected odom jump" in line]
    assert abs(conv.normalize_angle(engine._pose.theta - last.theta)) < math.radians(
        1.0
    )  # noqa: SLF001


def test_a_robot_without_odometry_still_gets_the_lidar_s():
    class Bare(_Robot):
        def get_odom(self):
            return None

    path = _path()
    robot = Bare(path)
    sensors = _wrapped(robot)
    for _ in range(len(path) - 1):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        handed = sensors.get_odom()
        robot.advance()
    # The chain starts where the robot did and follows the lidar alone.
    moved = _motion(path[0], path[-2])
    assert handed is not None and handed.pose is not None
    assert math.hypot(handed.pose.x - moved.x, handed.pose.y - moved.y) < 0.06


class _Heights(_Robot):
    """A robot whose lidars, one cloud each, stand at ``heights``; ``None`` is a 3D lidar.

    The scan handed on merges them all, as SLAM's sensors merge their lidars.
    """

    def __init__(self, path, heights, **kw):
        super().__init__(path, three_d=False, **kw)
        self.heights, self.frames = heights, []

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        _NOW[0] += TICK_S
        self.frames = []
        for h in self.heights:
            cloud = _room_cloud(
                self.path[self.i], self.rng, n=800 if h is not None else 6000
            )
            if h is not None:
                cloud[:, 2] = h
            self.frames.append((f"lidar at {h}", _Scan(cloud)))
        merged = np.vstack([s.cloud_xyz for _, s in self.frames])
        scan = _Scan(merged)
        scan.cloud_xyz = None  # a merged scan carries no 3D points
        scan.to_points = lambda: merged[:, :2]
        return scan

    def mapping_frames(self):
        return list(self.frames)


def test_2d_lidars_at_two_heights_are_2d():
    # tracer2a, 2026-12-14: rplidar at 0.21 m and top-rplidar at 1.2 m. Their
    # clouds together span a meter of height; on one restart in three lidar
    # odometry took that for a 3D lidar, held the wheels' guess on 967 frames
    # in 968, and did not watch for slip.
    robot = _Heights(_path(), heights=(0.21, 1.2))
    sensors = _wrapped(robot)
    for _ in range(5):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        sensors.get_odom()
        robot.advance()
    status = sensors.status()
    assert status["watching"] and not status["active"]


def test_a_3d_lidar_beside_a_2d_one_is_3d():
    robot = _Heights(_path(), heights=(None, 0.21))
    sensors = _wrapped(robot)
    for _ in range(5):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        sensors.get_odom()
        robot.advance()
    status = sensors.status()
    assert status["active"] and not status["watching"]


# -- a 2D lidar under auto: the wheels lead, the lidar watches them -----------


def _line(steps: int, step_m: float = 0.04):
    """Straight along the room's middle, 0.4 m/s at ``TICK_S``."""
    return [conv.Pose2D(1.5 + step_m * i, 3.5, 0.0) for i in range(steps + 1)]


def _watch_drive(robot, sensors):
    """Every reading handed on over the robot's path, and the status after each."""
    out = []
    for _ in range(len(robot.path) - 1):
        sensors.get_scan(max_age_s=0.75, fresh=True)
        out.append((sensors.get_odom(), robot.last, dict(sensors.status())))
        robot.advance()
    return out


def test_a_2d_lidar_with_good_wheels_only_watches():
    robot = _Robot(_path(), three_d=False)
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    # Every reading is the robot's own, untouched.
    assert all(handed is raw for handed, raw, _status in seen)
    status = sensors.status()
    assert status["watching"] and not status["active"] and status["slips"] == 0
    # It looks at five scans a second, not all ten.
    assert 0.4 * len(seen) < status["frames"] < 0.6 * len(seen)


def test_wheels_a_little_short_or_long_are_not_slip():
    # 8% too much travel and turning is ordinary wheel odometry.
    robot = _Robot(_path(), scale=1.08, three_d=False)
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    assert sensors.status()["slips"] == 0
    assert all(handed is raw for handed, raw, _status in seen)


def test_wheels_that_report_turning_that_does_not_happen_hand_over_to_the_lidar():
    # IILABS 3D's wheel-slip run: 6 degrees a second of turning the robot does not do.
    spin = math.radians(6.0) * TICK_S
    path = _line(100)
    robot = _Robot(path, three_d=False, bias=lambda i: (0.0, 0.0, spin))
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    status = sensors.status()
    assert status["slip"] and status["active"] and status["slips"] == 1
    began = next(i for i, (_h, _r, st) in enumerate(seen) if st["slip"])
    assert began * TICK_S < 2.0
    # From then on the heading handed on stays put; the wheels' own turned on.
    handed = [h.pose.theta for h, _r, _st in seen]
    assert abs(conv.normalize_angle(handed[-1] - handed[began])) < math.radians(1.5)
    assert abs(robot.last.pose.theta) > math.radians(50.0)
    # Nothing jumped when the lidar took over.
    steps = [
        _motion(a.pose, b.pose) for (a, _r, _s), (b, _r2, _s2) in zip(seen, seen[1:])
    ]
    assert max(math.hypot(m.x, m.y) for m in steps) < 0.08
    assert max(abs(m.theta) for m in steps) < math.radians(2.0)
    assert seen[-1][0].heading_rad is None and seen[-1][0].vx == 0.1


def test_wheels_spinning_in_place_hand_over_to_the_lidar():
    # The robot stands still against something; its wheels report 0.3 m/s.
    still = [conv.Pose2D(5.0, 3.5, 0.3)] * 81
    robot = _Robot(still, three_d=False, bias=lambda i: (0.03, 0.0, 0.0))
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    assert sensors.status()["slip"]
    first, last = seen[0][0].pose, seen[-1][0].pose
    assert math.hypot(last.x - first.x, last.y - first.y) < 0.35
    wheels = robot.last.pose
    assert math.hypot(wheels.x, wheels.y) > 2.0


def test_after_the_slip_the_robot_s_own_odometry_carries_on_from_there():
    spin = math.radians(6.0) * TICK_S
    path = _line(200, 0.03)
    robot = _Robot(
        path, three_d=False, bias=lambda i: (0.0, 0.0, spin if 40 <= i < 80 else 0.0)
    )
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    status = sensors.status()
    assert status["slips"] == 1 and not status["slip"] and not status["active"]
    slipping = [st["slip"] for _h, _r, st in seen]
    assert not any(slipping[:40]) and any(slipping[40:90]) and not any(slipping[-20:])
    # Before the slip the readings are the robot's own; after it they move as
    # the robot's own do, from where the lidar left the pose.
    assert all(handed is raw for handed, raw, _st in seen[:40])
    for (a, ra, _sa), (b, rb, _sb) in zip(seen[-20:], seen[-19:]):
        got, own = _motion(a.pose, b.pose), _motion(ra.pose, rb.pose)
        assert (got.x, got.y, got.theta) == pytest.approx(
            (own.x, own.y, own.theta), abs=1e-9
        )
    # Of the 24 degrees the wheels invented, only what passed before the lidar took over is left.
    assert abs(seen[-1][0].pose.theta) < math.radians(9.0)
    assert abs(robot.last.pose.theta) > math.radians(20.0)
    steps = [
        _motion(a.pose, b.pose) for (a, _r, _s), (b, _r2, _s2) in zip(seen, seen[1:])
    ]
    assert max(abs(m.theta) for m in steps) < math.radians(2.0)


def test_what_moves_around_a_parked_robot_is_not_slip():
    # The wheels report nothing; the room slides past the lidar (an elevator's doors, a crowd).
    drift = [conv.Pose2D(5.0 + 0.02 * i, 3.5, 0.0) for i in range(81)]
    robot = _Robot(drift, scale=0.0, three_d=False)
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    assert sensors.status()["slips"] == 0
    assert all(handed is raw for handed, raw, _st in seen)


def test_one_wild_registration_is_not_slip():
    # A slow robot; from one scan on the lidar's pose sits 15 cm aside (a
    # registration gone wrong, or a knock): one frame's disagreement, however
    # large, is not wheels slipping.
    wheels = _line(100, 0.01)
    path = [
        conv.Pose2D(p.x, p.y + (0.15 if i >= 50 else 0.0), 0.0)
        for i, p in enumerate(wheels)
    ]
    robot = _Robot(path, three_d=False)
    robot.advance = lambda: _advance_by(robot, wheels)
    sensors = _wrapped(robot)
    _watch_drive(robot, sensors)
    assert sensors.status()["slips"] == 0


def _advance_by(robot, wheels):
    """The wheels follow ``wheels`` while the scans come from ``robot.path``."""
    robot.wheel = conv.compose_poses(
        robot.wheel, _motion(wheels[robot.i], wheels[robot.i + 1])
    )
    robot.i += 1


def test_a_heading_sensor_that_is_right_leads_and_there_is_no_slip():
    # The wheels' own heading drifts, but SLAM turns by the heading sensor, which does not.
    spin = math.radians(6.0) * TICK_S
    robot = _Robot(
        _line(100), three_d=False, bias=lambda i: (0.0, 0.0, spin), heading="true"
    )
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    assert sensors.status()["slips"] == 0
    assert all(handed is raw for handed, raw, _st in seen)


def test_a_robot_whose_odometry_reports_no_pose_is_not_watched():
    robot = _Robot(_path(), three_d=False, poses=False)
    sensors = _wrapped(robot)
    seen = _watch_drive(robot, sensors)
    assert all(handed is raw for handed, raw, _st in seen)
    assert not sensors.status()["watching"] and sensors.status()["frames"] == 0


def test_on_a_slope_a_2d_lidar_s_scans_are_not_used():
    # Pitched 10 degrees, a 2D lidar sees floor ahead: the wheels carry the pose.
    path = _line(60)
    robot = _Robot(path, three_d=False, lean=(0.0, math.radians(10.0)))
    sensors = _wrapped(robot, mode="on")
    pose, _odom = _drive(robot, sensors)
    assert sensors.status()["frames"] == 0
    assert math.hypot(pose.x - path[-2].x, pose.y - path[-2].y) < 1e-6
    # Under auto the same robot is not judged to be slipping, whatever the scans say.
    robot = _Robot(
        path,
        three_d=False,
        lean=(0.0, math.radians(10.0)),
        bias=lambda i: (0.03, 0.0, 0.0),
    )
    sensors = _wrapped(robot)
    _watch_drive(robot, sensors)
    assert sensors.status()["slips"] == 0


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
