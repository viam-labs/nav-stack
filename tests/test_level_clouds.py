"""Leveling 3D lidar clouds by the robot's lean before the height band.

AgiBot X2 (2026-12-14): standing, the robot leans about 5 degrees forward. Its
chest lidar's cloud, placed by the mount alone, shows the floor rising ahead,
and 44% of the points in SLAM's 0.15-2 m band were floor from about 2 m out: a
wall that moved with the robot. Turned level by the lean first, the floor stays
out of the band.
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.config import SlamConfig
from src.geom import conversions as conv
from src.slam_builtin import plane_odom

LEAN = math.radians(5.0)  # nose down
LIDAR_Z = 1.0


def _room(seed: int = 0) -> np.ndarray:
    """World points (level, floor at z=0): the floor ahead and a wall 5 m ahead."""
    rng = np.random.default_rng(seed)
    floor = np.column_stack(
        [rng.uniform(0.5, 4.9, 3000), rng.uniform(-3, 3, 3000), np.zeros(3000)]
    )
    wall = np.column_stack(
        [np.full(2000, 5.0), rng.uniform(-3, 3, 2000), rng.uniform(0.0, 2.5, 2000)]
    )
    return np.vstack([floor, wall])


def _ry(a: float) -> np.ndarray:
    return np.array(
        [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    )


def _seen_from_leaning_robot(world: np.ndarray, pitch: float = LEAN) -> np.ndarray:
    """``world`` in the frame of a level lidar 1 m up a robot pitched ``pitch`` about its feet."""
    base = world @ _ry(pitch)  # R^T applied to row vectors: world -> leaning base
    return base - np.array([0.0, 0.0, LIDAR_Z])


def _prepare(pts: np.ndarray, level) -> np.ndarray:
    return conv.prepare_lidar_point_cloud(
        pts, z=LIDAR_Z, z_min=0.15, z_max=2.0, level=level
    )


def test_level_points_undoes_a_lean_and_keeps_the_heading():
    world = _room()
    base = world @ _ry(LEAN)
    assert np.allclose(conv.level_points(base, 0.0, LEAN), world, atol=1e-9)
    # Roll, then pitch: a robot leaning both ways comes out level too.
    roll = math.radians(3.0)
    rx = np.array(
        [
            [1, 0, 0],
            [0, math.cos(roll), -math.sin(roll)],
            [0, math.sin(roll), math.cos(roll)],
        ]
    )
    # world -> base for a robot whose attitude is Ry(pitch) Rx(roll)
    leaning = (np.linalg.inv(_ry(LEAN) @ rx) @ world.T).T
    assert np.allclose(conv.level_points(leaning, roll, LEAN), world, atol=1e-9)
    # Extra columns (intensity) ride along.
    with_i = np.column_stack([base, np.arange(len(base))])
    assert np.array_equal(conv.level_points(with_i, 0.0, LEAN)[:, 3], with_i[:, 3])


def test_a_leaning_robot_keeps_the_floor_out_of_the_band_when_leveled():
    cloud = _seen_from_leaning_robot(_room())
    plain = _prepare(cloud, None)
    leveled = _prepare(cloud, (0.0, LEAN))
    floor_in_band = lambda pts: int(np.sum(pts[:, 0] < 4.8))  # noqa: E731 - everything short of the wall is floor
    # Placed by the mount alone, the floor rises into the band from about
    # 0.15 / sin(5 deg) = 1.7 m out.
    assert floor_in_band(plain) > 1000
    assert np.min(plain[plain[:, 0] < 4.8, 0]) == pytest.approx(1.72, abs=0.1)
    # Leveled, none of it does, and the wall stays (heights 0.15 to 2 m).
    assert floor_in_band(leveled) == 0
    assert len(leveled) > 1000
    assert leveled[:, 2].min() >= 0.15 and leveled[:, 2].max() <= 2.0


def test_a_2d_lidar_is_not_leveled():
    rng = np.random.default_rng(1)
    ring = np.column_stack(
        [
            5 * np.cos(rng.uniform(0, 6.28, 500)),
            5 * np.sin(rng.uniform(0, 6.28, 500)),
            np.zeros(500),
        ]
    )
    assert conv.cloud_is_planar(ring)
    a = conv.prepare_lidar_point_cloud(ring, z=0.3, z_min=0.0, z_max=2.0)
    b = conv.prepare_lidar_point_cloud(
        ring, z=0.3, z_min=0.0, z_max=2.0, level=(0.0, LEAN)
    )
    assert np.array_equal(a, b)


def test_a_cloud_already_in_base_link_is_leveled_too():
    base = _seen_from_leaning_robot(_room()) + np.array([0.0, 0.0, LIDAR_Z])
    out = conv.prepare_lidar_point_cloud(
        base, points_in_base_link=True, z_min=0.15, z_max=2.0, level=(0.0, LEAN)
    )
    assert int(np.sum(out[:, 0] < 4.8)) == 0


# -- SLAM's sensors on the robot ------------------------------------------------


def _pcd(points: np.ndarray) -> bytes:
    head = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n"
    )
    return (
        head + "\n".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in points) + "\n"
    ).encode()


@pytest.fixture
def sensors():
    from src.slam_builtin.io_sensors import BuiltinSensors

    def make(odom_reader=None, **extra):
        cfg = SlamConfig.from_dict(
            {
                "base": "b",
                "shm_name": "",
                "lidars": [
                    {"name": "l", "z_min": 0.15, "z_max": 2.0, "mount": {"z": LIDAR_Z}}
                ],
                **extra,
            }
        )
        loop = asyncio.new_event_loop()
        made.append(loop)
        s = BuiltinSensors(
            cfg=cfg,
            cameras={},
            movement_sensor=None,
            heading_sensor=None,
            shm_lidar=None,
            loop=loop,
            odom_reader=odom_reader,
        )
        return s, cfg.lidars[0]

    made: list = []
    yield make
    for loop in made:
        loop.close()


def _lean_sample(s, roll=0.0, pitch=LEAN, age_s=0.0):
    """An odometry sample with a lean, recorded as the sampler records one."""
    reading = conv.OdomReading(0.0, 0.0, 0.0, roll=roll, pitch=pitch)
    s._record_sample(reading, time.monotonic() - age_s)  # noqa: SLF001


def test_slam_levels_a_3d_cloud_by_the_newest_lean(sensors):
    s, lidar = sensors()
    raw = _pcd(_seen_from_leaning_robot(_room()))
    plain = s._pcd_to_scan(raw, lidar)  # noqa: SLF001 - no lean known yet
    assert not plain.leveled and int(np.sum(plain.cloud_xyz[:, 0] < 4.8)) > 1000

    _lean_sample(s)
    scan = s._pcd_to_scan(raw, lidar)  # noqa: SLF001
    assert scan.leveled
    assert int(np.sum(scan.cloud_xyz[:, 0] < 4.8)) == 0


class _Reader:
    def __init__(self):
        self.asked = 0

    def want_lean(self):
        self.asked += 1


def test_the_first_3d_cloud_has_the_odometry_reader_fetch_the_lean(sensors):
    # A wheel or leg odometry reader reads no orientation unless asked; without
    # it a real robot would have no lean to level by.
    reader = _Reader()
    s, lidar = sensors(odom_reader=reader)
    ring = np.column_stack(
        [5 * np.cos(np.linspace(0, 6.2, 400)), 5 * np.sin(np.linspace(0, 6.2, 400))]
    )
    s._pcd_to_scan(_pcd(np.column_stack([ring, np.zeros(400)])), lidar)  # noqa: SLF001
    assert reader.asked == 0  # a 2D lidar costs nothing
    raw = _pcd(_seen_from_leaning_robot(_room()))
    s._pcd_to_scan(raw, lidar)  # noqa: SLF001
    s._pcd_to_scan(raw, lidar)  # noqa: SLF001
    assert reader.asked == 1

    off = _Reader()
    s, lidar = sensors(odom_reader=off, level_3d_clouds=False)
    s._pcd_to_scan(raw, lidar)  # noqa: SLF001
    assert off.asked == 0


@pytest.mark.parametrize(
    "why, extra, age_s, pitch",
    [
        ("the setting is off", {"level_3d_clouds": False}, 0.0, LEAN),
        ("the lean is stale", {}, 5.0, LEAN),
        ("the sensor reports no orientation", {}, 0.0, None),
    ],
)
def test_slam_does_not_level_when(sensors, why, extra, age_s, pitch):
    s, lidar = sensors(**extra)
    _lean_sample(s, pitch=pitch, age_s=age_s)
    assert s.lean_now() is None, why
    assert not s._pcd_to_scan(_pcd(_seen_from_leaning_robot(_room())), lidar).leveled  # noqa: SLF001


def test_a_small_lean_is_not_leveled_by_and_leveling_holds_until_the_lean_is_gone(
    sensors,
):
    # On IILABS's level floor the IMU read 0.5 +- 0.3 degrees; leveling by that
    # wobble moved the band from frame to frame and SLAM's error grew 1-2 cm.
    s, lidar = sensors()
    raw = _pcd(_seen_from_leaning_robot(_room()))
    for pitch_deg, leveled in (
        (0.8, False),
        (1.4, False),
        (1.6, True),
        (1.2, True),
        (0.9, False),
        (1.4, False),
    ):
        _lean_sample(s, pitch=math.radians(pitch_deg))
        assert s._pcd_to_scan(raw, lidar).leveled is leveled, pitch_deg  # noqa: SLF001
    assert conv.keeps_leveling(False, 0.0, math.radians(1.5))
    assert not conv.keeps_leveling(
        True, math.radians(0.7), math.radians(0.7)
    )  # 0.99 deg in all
    assert conv.keeps_leveling(True, math.radians(0.75), math.radians(0.75))  # 1.06 deg


def test_slam_does_not_level_a_2d_lidar(sensors):
    s, lidar = sensors()
    _lean_sample(s)
    ring = np.column_stack([np.full(50, 4.0), np.linspace(-2, 2, 50), np.zeros(50)])
    assert not s._pcd_to_scan(_pcd(ring), lidar).leveled  # noqa: SLF001


# -- lidar odometry -------------------------------------------------------------


class _Scan:
    def __init__(self, cloud, leveled):
        self.cloud_xyz, self.leveled = cloud, leveled

    def to_points(self):
        return self.cloud_xyz[:, :2]


class _Robot:
    """A robot standing still, leaning, whose 3D scans were made leveled or not."""

    def __init__(self, leveled):
        self.leveled, self.n = leveled, 0

    def get_scan(self, *a, **k):
        self.n += 1
        return _Scan(_room(self.n), self.leveled)

    def get_odom(self):
        return conv.OdomReading(
            0.0, 0.0, 0.0, pose=conv.Pose2D(0.0, 0.0, 0.0), roll=0.0, pitch=LEAN
        )


@pytest.mark.parametrize("leveled", [True, False])
def test_lidar_odometry_does_not_level_a_frame_twice(monkeypatch, leveled):
    tilts = []
    step = plane_odom.PlaneOdometry.step

    def spy(self, pts, guess=None, *, tilt=None):
        tilts.append(tilt)
        return step(self, pts, guess, tilt=tilt)

    monkeypatch.setattr(plane_odom.PlaneOdometry, "step", spy)
    robot = _Robot(leveled)
    cfg = SlamConfig.from_dict({"base": "b", "lidars": [{"name": "l"}]})
    wrapped = plane_odom.wrap_sensors(robot, cfg)
    for _ in range(3):
        wrapped.get_scan()
        wrapped.get_odom()
    assert tilts
    if leveled:
        assert all(t is None for t in tilts)
    else:
        assert all(t is not None and t[1] == pytest.approx(LEAN) for t in tilts)


# -- the replay -----------------------------------------------------------------


def _replay_run(root: Path, pitch: float = LEAN) -> Path:
    from tools.fetch_iilabs3d import _PLACEHOLDER_K
    from tools.fetch_openloris import _tf_entry

    run = root / "lean"
    cloud = run / "lidar3d"
    cloud.mkdir(parents=True)
    pts = _seen_from_leaning_robot(_room(), pitch).astype(np.float32)
    np.save(cloud / "points.npy", np.vstack([pts, pts]))
    np.save(cloud / "offsets.npy", np.array([0, len(pts), 2 * len(pts)]))
    np.save(cloud / "stamps.npy", np.array([10.0, 10.1]))
    (cloud / "spec.yaml").write_text(yaml.safe_dump({"floor_z_base_link_m": 0.0}))
    mount = np.eye(4)
    mount[2, 3] = LIDAR_Z
    entries = [
        _tf_entry("base_link", "lidar3d_link", mount),
        _tf_entry("base_link", "camera_front_link", np.eye(4)),
        _tf_entry("camera_front_link", "camera_front_color_frame", np.eye(4)),
        _tf_entry("camera_front_link", "camera_front_depth_frame", np.eye(4)),
        _tf_entry(
            "camera_front_color_frame", "camera_front_color_optical_frame", np.eye(4)
        ),
        _tf_entry(
            "camera_front_depth_frame", "camera_front_depth_optical_frame", np.eye(4)
        ),
    ]
    (run / "transformations.yaml").write_text(yaml.safe_dump(entries))
    for kind in ("color", "depth"):
        (run / "camera_front" / kind / "images").mkdir(parents=True)
        (run / "camera_front" / kind / "intrinsics.yaml").write_text(
            yaml.safe_dump(_PLACEHOLDER_K)
        )
    np.savetxt(
        run / "gt_poses.txt", [[10.0, 0, 0, 0, 0, 0, 0, 1], [10.1, 0, 0, 0, 0, 0, 0, 1]]
    )
    np.savetxt(run / "imu_tilt.txt", [[9.0, 0.0, pitch], [11.0, 0.0, pitch]])
    return root


def test_the_replay_does_not_level_by_a_small_lean(tmp_path):
    from tools.vision_eval import lilocbench as lb

    seq = lb.LilocSequence(_replay_run(tmp_path, pitch=math.radians(0.8)), "lean")
    seq.lidars = (lb.LIDAR3D,)
    assert not seq.scan(10.0).leveled


def test_the_replay_levels_3d_clouds_by_the_imu_and_follows_the_setting(tmp_path):
    from tools.vision_eval import lilocbench as lb
    from tools.vision_eval.replay import follow_config

    seq = lb.LilocSequence(_replay_run(tmp_path), "lean")
    seq.lidars = (lb.LIDAR3D,)
    scan = seq.scan(10.0)
    assert scan.leveled and int(np.sum(scan.cloud_xyz[:, 0] < 4.8)) == 0

    follow_config(
        seq,
        SlamConfig.from_dict(
            {"base": "b", "lidars": [{"name": "l"}], "level_3d_clouds": False}
        ),
    )
    scan = seq.scan(10.0)
    assert not scan.leveled and int(np.sum(scan.cloud_xyz[:, 0] < 4.8)) > 1000


# -- navigation's own obstacle clouds -------------------------------------------


def test_navigation_levels_its_3d_obstacle_clouds_by_slams_lean():
    from src.nav.io.viam_io import ViamWorldIO

    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidars": [
                {"name": "l", "z_min": 0.15, "z_max": 2.0, "mount": {"z": LIDAR_Z}}
            ],
        }
    )
    lidar = cfg.lidars[0]
    raw = _pcd(_seen_from_leaning_robot(_room()))
    loop = asyncio.new_event_loop()
    try:
        from unittest.mock import MagicMock

        def world(lean):
            return ViamWorldIO(
                slam=MagicMock(),
                base=MagicMock(),
                loop=loop,
                cameras={},
                lidars=[lidar],
                lean_provider=lean,
            )

        ahead = lambda scan: int(np.sum(np.asarray(scan.to_points())[:, 0] < 4.8))  # noqa: E731
        assert ahead(world(None)._pcd_to_scan(raw, lidar)) > 10  # noqa: SLF001 - the floor as obstacles
        assert ahead(world(lambda: (0.0, LEAN))._pcd_to_scan(raw, lidar)) == 0  # noqa: SLF001

        # A lean that cannot be read leaves the cloud as mounted.
        def broken():
            raise RuntimeError("SLAM restarting")

        assert ahead(world(broken)._pcd_to_scan(raw, lidar)) > 10  # noqa: SLF001
    finally:
        loop.close()
