"""The live body: joints read from a robot, parts and the self-return filter."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.geom import conversions as conv
from src.robot_body import live
from src.robot_body.frames import FrameTree

from .test_robot_body import _robot


class _Arm:
    def __init__(self, joints):
        self.joints = list(joints)
        self.reads = 0
        self.fail = False

    async def get_joint_positions(self):
        self.reads += 1
        if self.fail:
            raise RuntimeError("resource not initialized")
        return SimpleNamespace(values=list(self.joints))


class _Robot:
    """The parts of a RobotClient the tracker uses."""

    def __init__(self, configs, arm: _Arm, pose_offset_mm: float = 0.0):
        self.configs = configs
        self.arm = arm
        self.pose_offset_mm = pose_offset_mm
        self.resource_names = [
            SimpleNamespace(name="base", subtype="base"),
            SimpleNamespace(name="arm", subtype="arm"),
            SimpleNamespace(name="gripper", subtype="gripper"),
        ]

    async def get_frame_system_config(self):
        return self.configs

    def get_component(self, resource_name):
        assert resource_name.name == "arm"
        return self.arm

    async def get_pose(self, name, destination):
        # viam-server's own answer: the arm's end, in the Viam base frame.
        tree = FrameTree.from_configs(self.configs)
        solved = tree.solve({"arm": self.arm.joints})
        rel = np.linalg.inv(solved[destination]["output"]) @ solved[name]["output"]
        x, y, z = rel[:3, 3] * 1000.0
        pose = SimpleNamespace(
            x=x + self.pose_offset_mm, y=y, z=z, o_x=0.0, o_y=0.0, o_z=1.0, theta=0.0
        )
        return SimpleNamespace(pose=pose)


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def _loaded(arm: _Arm, **kw) -> live.BodyTracker:
    tracker = live.BodyTracker("base", live.BodySettings(**kw))
    _run(tracker._load(_Robot(_robot(), arm)))  # noqa: SLF001
    return tracker


def test_settings_from_config():
    assert live.BodySettings.from_attrs({}).enabled
    assert not live.BodySettings.from_attrs({"robot_body": False}).enabled
    s = live.BodySettings.from_attrs(
        {"robot_body": {"rate_hz": 10, "exclude": ["mast"]}}
    )
    assert (s.rate_hz, s.exclude) == (10.0, ("mast",))
    with pytest.raises(ValueError):
        live.BodySettings.from_attrs({"robot_body": {"rate_hz": 0}})
    with pytest.raises(ValueError):
        live.BodySettings.from_attrs({"robot_body": "yes"})


def test_an_arm_with_its_gripper_is_one_part_and_a_mast_another():
    tracker = _loaded(_Arm([0.0, 0.0]))
    parts = {p.name: p for p in tracker.parts()}
    assert set(parts) == {"arm", "mast"}
    arm = parts["arm"]
    # Mounted 0.25 m ahead, reaching 0.7 m, gripper box to 1.1 m.
    assert arm.x_min == pytest.approx(0.25)
    assert arm.x_max == pytest.approx(1.1)
    assert (arm.z_min, arm.z_max) == pytest.approx((0.36, 0.44))
    status = tracker.status()
    assert status["moving_frames"] == ["arm"] and status["unread_frames"] == []
    assert status["pose_check"]["state"] == "ok"
    assert status["pose_check"]["by_frame_mm"] == {"arm": pytest.approx(0.0, abs=1e-6)}


def test_the_robot_seeing_its_arm_is_filtered_out_and_the_wall_past_it_is_not():
    tracker = _loaded(_Arm([0.0, 0.0]))
    pts = np.array(
        [
            [0.6, 0.0, 0.4],  # the upper arm
            [1.05, 0.0, 0.4],  # the gripper
            [1.3, 0.0, 0.4],  # a wall past the gripper
            [0.6, 0.0, 0.1],  # the floor-level box under the arm
        ]
    )
    assert tracker.self_returns(pts).tolist() == [True, True, False, False]
    # Through point-cloud prep, as SLAM and navigation read a lidar.
    kept = conv.prepare_lidar_point_cloud(
        pts,
        points_in_base_link=True,
        z_min=0.0,
        z_max=2.0,
        self_filter=tracker.self_returns,
    )
    assert kept.tolist() == pts[2:].tolist()


def test_a_moving_arm_filters_where_it_was_and_where_it_is():
    arm = _Arm([0.0, 0.0])
    tracker = _loaded(arm)
    arm.joints = [90.0, 0.0]  # swung to the left
    _run(tracker._refresh())  # noqa: SLF001
    assert tracker.snapshot.moving
    left = (
        tracker.parts()[0] if tracker.parts()[0].name == "arm" else tracker.parts()[1]
    )
    assert left.y_max == pytest.approx(0.85)
    old_spot, new_spot = [0.6, 0.0, 0.4], [0.25, 0.6, 0.4]
    assert tracker.self_returns(np.array([old_spot, new_spot])).tolist() == [True, True]
    # Still again: only where it is now.
    _run(tracker._refresh())  # noqa: SLF001
    assert not tracker.snapshot.moving
    assert tracker.self_returns(np.array([old_spot, new_spot])).tolist() == [
        False,
        True,
    ]


def test_an_arm_that_stops_answering_keeps_its_pose_and_is_asked_less():
    arm = _Arm([0.0, 0.0])
    tracker = _loaded(arm)
    arm.fail = True
    for _ in range(3):
        _run(tracker._refresh())  # noqa: SLF001
    reads = arm.reads
    _run(tracker._refresh())  # noqa: SLF001
    assert arm.reads == reads  # backed off
    assert tracker.status()["unread_frames"] == ["arm"]
    assert tracker.parts()[0].x_max == pytest.approx(1.1)


def test_a_frame_system_far_from_viam_server_is_reported():
    tracker = live.BodyTracker("base", live.BodySettings())
    _run(tracker._load(_Robot(_robot(), _Arm([0.0, 0.0]), pose_offset_mm=50.0)))  # noqa: SLF001
    check = tracker.status()["pose_check"]
    assert check["state"] == "off"
    assert check["worst_mm"] == pytest.approx(50.0)


def test_a_pose_check_that_cannot_run_says_why_and_is_tried_again():
    class _NoPose(_Robot):
        async def get_pose(self, name, destination):
            raise RuntimeError("stream closed")

    robot = _NoPose(_robot(), _Arm([0.0, 0.0]))
    tracker = live.BodyTracker("base", live.BodySettings())
    _run(tracker._load(robot))  # noqa: SLF001
    assert tracker.status()["pose_check"] == {
        "state": "unavailable",
        "detail": "RuntimeError: stream closed",
    }
    robot.__class__ = _Robot  # the server answers again
    _run(tracker._check_against_viam(robot))  # noqa: SLF001
    assert tracker.status()["pose_check"]["state"] == "ok"


def test_an_error_names_its_kind_and_clears_once_reads_work_again():
    arm = _Arm([0.0, 0.0])
    tracker = _loaded(arm)
    arm.fail = True
    for _ in range(3):
        _run(tracker._refresh())  # noqa: SLF001
    assert "RuntimeError: resource not initialized" in tracker.status()["last_error"]
    arm.fail = False
    tracker._retry_at.clear()  # noqa: SLF001  (skip the back-off wait)
    _run(tracker._refresh())  # noqa: SLF001
    assert "last_error" not in tracker.status()
    assert live._describe(KeyError(31)) == "KeyError: 31"  # noqa: SLF001


def test_a_robot_without_moving_parts_reads_no_joints():
    configs = [
        c for c in _robot() if c["frame"]["referenceFrame"] not in ("arm", "gripper")
    ]

    class _Still(_Robot):
        def get_component(self, resource_name):
            raise AssertionError("nothing to read")

    tracker = live.BodyTracker("base", live.BodySettings())
    _run(tracker._load(_Still(configs, _Arm([]))))  # noqa: SLF001
    assert [p.name for p in tracker.parts()] == ["mast"]
    assert tracker.status()["moving_frames"] == []


def test_one_tracker_per_base_shared_until_the_last_release():
    robot = _Robot(_robot(), _Arm([0.0, 0.0]))
    loop = asyncio.new_event_loop()
    try:
        a = live.acquire("base", live.BodySettings(), robot, loop)
        b = live.acquire("base", live.BodySettings(), robot, loop)
        assert a is b and live.get("base") is a
        live.release(a)
        assert live.get("base") is a
        live.release(b)
        assert live.get("base") is None
        assert (
            live.acquire("base", live.BodySettings(enabled=False), robot, loop) is None
        )
        loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()


def test_gripper_inputs_in_radians_become_degrees():
    model = live.FrameTree.from_configs(_robot()).frames["arm"].model
    assert live._radians_to_model_units(
        model, [math.pi / 2, -math.pi]
    ) == pytest.approx([90.0, -180.0])  # noqa: SLF001


def test_the_same_frame_system_in_another_order_is_not_a_change():
    robot = _Robot(_robot(), _Arm([0.0, 0.0]))
    tracker = live.BodyTracker("base", live.BodySettings())
    _run(tracker._load(robot))  # noqa: SLF001
    tree = tracker._tree  # noqa: SLF001
    robot.configs = list(reversed(robot.configs))
    tracker._loaded_at = 0.0  # noqa: SLF001
    _run(tracker._load(robot))  # noqa: SLF001
    assert tracker._tree is tree  # noqa: SLF001


def test_a_cord_hanging_off_the_arm_is_dropped_and_a_chair_leg_is_not():
    tracker = _loaded(_Arm([0.0, 0.0]))
    # The forearm runs 0.65-0.95 m ahead, 6 cm thick, 0.4 m up. A slack cord
    # 8 cm beside it: two returns, a centimeter apart.
    cord = np.array([[0.80, 0.11, 0.40], [0.80, 0.11, 0.41]])
    # A chair's back or a leg as close on the other side: 3 cm across, a
    # column of returns.
    zs = np.linspace(0.33, 0.47, 10)
    leg = np.array([[0.80 + dx, -0.11, z] for z in zs for dx in (0.0, 0.03)])
    wall = np.array([[1.30, y, 0.40] for y in np.linspace(-0.2, 0.2, 5)])
    pts = np.vstack([cord, leg, wall])
    drop = tracker.self_returns(pts)
    assert drop[:2].all()  # the cord
    assert not drop[2 : 2 + len(leg)].any()  # the leg
    assert not drop[-len(wall) :].any()  # the wall past the gripper
    assert tracker.status()["cord_returns_dropped"] == 2


def test_cords_are_kept_when_turned_off():
    tracker = _loaded(_Arm([0.0, 0.0]), cord_max_points=0)
    cord = np.array([[0.80, 0.11, 0.40], [0.80, 0.11, 0.41]])
    assert not tracker.self_returns(cord).any()
    s = live.BodySettings.from_attrs(
        {"robot_body": {"cord_max_points": 6, "cord_max_size_m": 0.05}}
    )
    assert (s.cord_max_points, s.cord_max_size_m) == (6, 0.05)
    with pytest.raises(ValueError):
        live.BodySettings.from_attrs({"robot_body": {"cord_reach_m": -1}})


def test_small_clusters_counts_and_sizes():
    from src.robot_body.shapes import small_clusters

    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],  # a pair: small
            [1.0, 0.0, 0.0],  # alone: small
            *[[2.0, 0.0, 0.01 * k] for k in range(6)],  # six in a row: too many
        ]
    )
    got = small_clusters(pts, link_m=0.03, max_points=4, max_size_m=0.04)
    assert got.tolist() == [True, True, True] + [False] * 6
