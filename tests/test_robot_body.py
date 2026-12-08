"""The robot's body from its frame system: kinematics, membership, shapes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.robot_body import kinematics as k
from src.robot_body.frames import FrameTree
from src.robot_body.shapes import contains, hull, outline, outlines_in_band, z_range


def _box(x, y, z, cx=0.0, cy=0.0, cz=0.0, label=""):
    return {
        "box": {"dimsMm": {"x": x, "y": y, "z": z}},
        "center": {"x": cx, "y": cy, "z": cz, "oZ": 1.0},
        "label": label,
    }


def _frame(name, parent, pose=None, geometry=None, model=None, kinematics=None):
    frame = {
        "referenceFrame": name,
        "poseInObserverFrame": {"referenceFrame": parent, "pose": pose or {"oZ": 1.0}},
    }
    if geometry:
        frame["physicalObject"] = geometry
    out = {"frame": frame}
    if model:
        out["model"] = model
    if kinematics:
        out["kinematics"] = kinematics
    return out


# A two-link arm reaching along its x axis, turning about z at each joint:
# a 400 mm upper arm, then a 300 mm forearm.
ARM_MODEL = {
    "name": "arm",
    "links": [
        {"id": "root", "pose": {"translation": {"z": 100}}},
        {
            "id": "upper",
            "parent": "shoulder",
            "pose": {"translation": {"x": 400}},
            "collision": [_box(400, 80, 80, cx=200, label="upper")],
        },
        {
            "id": "fore",
            "parent": "elbow",
            "pose": {"translation": {"x": 300}},
            "collision": [_box(300, 60, 60, cx=150, label="fore")],
        },
    ],
    "joints": [
        {
            "id": "shoulder",
            "parent": "root",
            "type": "JOINT_TYPE_REVOLUTE",
            "axis": {"z": 1},
        },
        {
            "id": "elbow",
            "parent": "upper",
            "type": "JOINT_TYPE_REVOLUTE",
            "axis": {"z": 1},
        },
    ],
}

# The same arm as the SVA JSON an older viam-server sends in ``kinematics``.
ARM_SVA = {
    "name": "arm",
    "kinematic_param_type": "SVA",
    "links": [
        {"id": "root", "translation": {"x": 0, "y": 0, "z": 100}},
        {
            "id": "upper",
            "parent": "shoulder",
            "translation": {"X": 400, "Y": 0, "Z": 0},
            "geometry": {
                "type": "box",
                "x": 400,
                "y": 80,
                "z": 80,
                "translation": {"x": 200},
            },
        },
        {
            "id": "fore",
            "parent": "elbow",
            "translation": {"x": 300},
            "orientation": {
                "type": "euler_angles",
                "value": {"roll": 0, "pitch": 0, "yaw": 0},
            },
            "geometry": {
                "type": "box",
                "x": 300,
                "y": 60,
                "z": 60,
                "translation": {"x": 150},
            },
        },
    ],
    "joints": [
        {
            "id": "shoulder",
            "type": "revolute",
            "parent": "root",
            "axis": {"x": 0, "y": 0, "z": 1},
        },
        {
            "id": "elbow",
            "type": "revolute",
            "parent": "upper",
            "axis": {"X": 0, "Y": 0, "Z": 1},
        },
    ],
}


def _robot(arm_kinematics=False):
    """A base 600 x 500 mm, an arm on its front pointing forward, a gripper, a mast,
    and a camera on the wall that is not part of the robot.

    Viam's base frame is y forward, x right: the arm mounts at y = +250 mm,
    turned so its x axis points forward (+y).
    """
    arm_frame = (
        _frame(
            "arm",
            "base",
            {"y": 250, "z": 300, "oZ": 1, "theta": 90},
            kinematics=ARM_SVA,
        )
        if arm_kinematics
        else _frame(
            "arm", "base", {"y": 250, "z": 300, "oZ": 1, "theta": 90}, model=ARM_MODEL
        )
    )
    return [
        _frame("base", "world", geometry=_box(500, 600, 300, cz=150)),
        arm_frame,
        _frame("gripper", "arm", {"x": 50, "oZ": 1}, geometry=_box(100, 80, 80, cx=50)),
        _frame(
            "mast",
            "base",
            {"y": -200, "z": 300, "oZ": 1},
            geometry=_box(60, 60, 900, cz=450),
        ),
        _frame("lidar", "base", {"y": 280, "z": 200, "oZ": 1}),
        _frame(
            "wall-camera",
            "world",
            {"x": 3000, "z": 2000, "oZ": 1},
            geometry=_box(100, 100, 100),
        ),
    ]


def test_orientation_vector_matches_a_quaternion():
    # A 10 deg tilt about x after a 90 deg turn about z, both ways.
    q = (
        0.7044286399426635,
        -0.060474969089195044,
        0.062250968181421756,
        0.7044486399324408,
    )
    by_quat = k.quat_matrix(*q)
    by_ov = k.ov_matrix(
        0.002499710252626196,
        0.17290582019191297,
        0.9849351901482727,
        math.radians(0.83),
    )
    assert np.allclose(by_quat, by_ov, atol=1e-4)
    # The vector is where z points; theta turns about it.
    assert np.allclose(k.ov_matrix(1, 0, 0, 0) @ [0, 0, 1], [1, 0, 0])
    assert np.allclose(k.ov_matrix(0, 0, 1, math.pi / 2) @ [1, 0, 0], [0, 1, 0])


def test_a_two_link_arm_reaches_where_its_joints_put_it():
    model = k.model_from_proto(ARM_MODEL)
    assert model.dof == ["shoulder", "elbow"]
    assert model.output == "fore"
    end = model.end([90.0, -90.0])
    # Up 100, then 400 along y (shoulder at 90), then 300 along x (elbow back to 0).
    assert np.allclose(end[:3, 3], [0.3, 0.4, 0.1], atol=1e-9)
    upper, fore = model.shapes([90.0, -90.0])
    # A link's shape is drawn where the link starts.
    assert np.allclose(upper.pose[:3, 3], [0.0, 0.2, 0.1], atol=1e-9)
    assert np.allclose(fore.pose[:3, 3], [0.15, 0.4, 0.1], atol=1e-9)


def test_the_sva_json_poses_the_arm_as_the_model_does():
    a = k.model_from_proto(ARM_MODEL)
    b = k.model_from_sva(ARM_SVA)
    q = [37.0, -61.0]
    assert np.allclose(a.end(q), b.end(q), atol=1e-12)
    for sa, sb in zip(a.shapes(q), b.shapes(q)):
        assert np.allclose(sa.pose, sb.pose, atol=1e-12)
        assert sa.size == pytest.approx(sb.size)


def test_a_prismatic_joint_slides_in_millimeters():
    model = k.model_from_proto(
        {
            "links": [
                {"id": "carriage", "parent": "rail", "pose": {"translation": {}}}
            ],
            "joints": [
                {"id": "rail", "type": "JOINT_TYPE_PRISMATIC", "axis": {"x": 1}}
            ],
        }
    )
    assert np.allclose(model.end([250.0])[:3, 3], [0.25, 0.0, 0.0])


def test_a_mimic_joint_follows_its_leader_and_takes_no_input():
    model = k.model_from_proto(
        {
            "links": [
                {"id": "a", "parent": "j1", "pose": {"translation": {"x": 100}}},
                {"id": "b", "parent": "j2", "pose": {"translation": {"x": 100}}},
            ],
            "joints": [
                {"id": "j1", "type": "JOINT_TYPE_REVOLUTE", "axis": {"z": 1}},
                {
                    "id": "j2",
                    "parent": "a",
                    "type": "JOINT_TYPE_REVOLUTE",
                    "axis": {"z": 1},
                    "mimic": {"joint": "j1", "multiplier": -1.0, "offset": 0.0},
                },
            ],
        }
    )
    assert model.dof == ["j1"]
    # j1 at 90 turns to +y; j2 at -90 turns back to +x.
    assert np.allclose(model.end([90.0])[:3, 3], [0.1, 0.1, 0.0], atol=1e-9)


def test_the_body_is_the_base_and_what_hangs_from_it():
    tree = FrameTree.from_configs(_robot())
    assert set(tree.body("base")) == {"base", "arm", "gripper", "mast", "lidar"}
    assert tree.moving(tree.body("base")) == ["arm"]
    assert tree.depends_on("gripper") == ["arm"]
    assert tree.depends_on("lidar") == []
    labels = {s.label for s in tree.shapes_in("base", {"arm": [0.0, 0.0]})}
    assert labels == {"base", "arm:upper", "arm:fore", "gripper", "mast"}


@pytest.mark.parametrize("sva", [False, True])
def test_the_gripper_is_posed_in_base_link_axes(sva):
    tree = FrameTree.from_configs(_robot(arm_kinematics=sva))
    # Arm straight out: mounted 250 mm ahead, reaches 700 mm, gripper 50 mm on.
    straight = tree.pose_in("gripper", "base", {"arm": [0.0, 0.0]})
    assert np.allclose(straight[:3, 3], [1.0, 0.0, 0.4], atol=1e-9)
    # Shoulder 90 deg: the arm swings to the robot's left (base_link +y).
    left = tree.pose_in("gripper", "base", {"arm": [90.0, 0.0]})
    assert np.allclose(left[:3, 3], [0.25, 0.75, 0.4], atol=1e-9)
    shapes = {s.label: s for s in tree.shapes_in("base", {"arm": [90.0, 0.0]})}
    assert np.allclose(shapes["gripper"].pose[:3, 3], [0.25, 0.8, 0.4], atol=1e-9)
    assert np.allclose(shapes["mast"].pose[:3, 3], [-0.2, 0.0, 0.75], atol=1e-9)


def test_points_on_the_arm_are_inside_and_the_wall_past_it_is_not():
    tree = FrameTree.from_configs(_robot())
    shapes = tree.shapes_in("base", {"arm": [0.0, 0.0]}, include_root=False)
    pts = np.array(
        [
            [0.6, 0.0, 0.4],  # on the upper arm
            [0.9, 0.03, 0.42],  # on the forearm
            [1.02, 0.0, 0.4],  # on the gripper
            [1.2, 0.0, 0.4],  # a wall 10 cm past the gripper
            [0.6, 0.0, 0.1],  # under the arm, at a 2D lidar's height
            [-0.2, 0.0, 1.0],  # on the mast
        ]
    )
    assert contains(shapes, pts).tolist() == [True, True, True, False, False, True]
    # A margin takes in what is close.
    assert contains(shapes, np.array([[1.13, 0.0, 0.4]]), pad=0.05).tolist() == [True]


def test_spheres_and_capsules_hold_what_is_inside_them():
    sphere = k.Shape("sphere", k.transform(None, (1.0, 0.0, 0.0)), (0.1,))
    capsule = k.Shape(
        "capsule", k.transform(k.rot_y(math.pi / 2), (0.0, 0.0, 0.5)), (0.05, 0.5)
    )
    pts = np.array(
        [
            [1.05, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [0.2, 0.0, 0.53],
            [0.3, 0.0, 0.5],
            [0.0, 0.1, 0.5],
        ]
    )
    assert contains([sphere, capsule], pts).tolist() == [
        True,
        False,
        True,
        False,
        False,
    ]


def test_outlines_seen_from_above_and_heights():
    tree = FrameTree.from_configs(_robot())
    shapes = {s.label: s for s in tree.shapes_in("base", {"arm": [0.0, 0.0]})}
    lo, hi = z_range(shapes["arm:upper"])
    assert (lo, hi) == pytest.approx((0.36, 0.44))
    poly = outline(shapes["arm:upper"])
    assert poly[:, 0].min() == pytest.approx(0.25)
    assert poly[:, 0].max() == pytest.approx(0.65)
    # Only shapes that reach into a height band count there: below the mast, the base.
    low = {s.label for s, _ in outlines_in_band(shapes.values(), 0.0, 0.25)}
    assert low == {"base"}
    high = {s.label for s, _ in outlines_in_band(shapes.values(), 0.35, 0.5)}
    assert {"arm:upper", "arm:fore", "gripper"} <= high


def test_hull_is_counterclockwise_and_drops_inner_points():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], dtype=float)
    h = hull(pts)
    assert len(h) == 4
    area = 0.5 * sum(
        h[i - 1][0] * h[i][1] - h[i][0] * h[i - 1][1] for i in range(len(h))
    )
    assert area == pytest.approx(1.0)
