"""Forward kinematics for the models in a Viam frame system.

viam-server's ``FrameSystemConfig`` carries, for every arm (and any other
component with joints), its kinematic model: links, joints and each link's
collision shapes. It sends it twice: ``model``, a ``KinematicModel`` message
(newer servers), and ``kinematics``, the model's JSON (SVA form, also for arms
that ship URDF). Both are read here as plain dicts (``MessageToDict``), so
this module needs no robot and no SDK.

Conventions, as viam-server uses them:

* A link's pose leads from where the link starts (its parent joint, or the
  model's origin) to where the next joint sits. Its collision shapes are drawn
  where the link starts: a URDF link's collision box, carried over unchanged.
* A joint turns (revolute, continuous) or slides (prismatic) along its axis by
  its input: degrees, or millimeters for a slide.
* The model ends at its output frame. Components mounted on it (a gripper on an
  arm) hang from there.

Everything returned is in meters and radians, as 4x4 transforms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

MM = 0.001
_POLE_EPS = (
    1e-4  # viam-server's defaultAngleEpsilon for an orientation vector at a pole
)


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------
def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Roll about x, then pitch about y, then yaw about z (URDF ``rpy``)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def quat_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def ov_matrix(ox: float, oy: float, oz: float, theta: float) -> np.ndarray:
    """Viam orientation vector (``theta`` in radians) as a rotation matrix.

    The vector is where the frame's z axis points and ``theta`` the turn about
    it: ``Rz(lon) Ry(lat) Rz(theta)``, as viam-server computes it.
    """
    n = math.sqrt(ox * ox + oy * oy + oz * oz)
    if n < 1e-12:
        ox, oy, oz = 0.0, 0.0, 1.0
    else:
        ox, oy, oz = ox / n, oy / n, oz / n
    lat = math.acos(max(-1.0, min(1.0, oz)))
    lon = math.atan2(oy, ox) if 1.0 - abs(oz) > _POLE_EPS else 0.0
    return rot_z(lon) @ rot_y(lat) @ rot_z(theta)


def axis_angle_matrix(x: float, y: float, z: float, theta: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-12 or abs(theta) < 1e-15:
        return np.eye(3)
    k = np.array([x, y, z]) / n
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * kx + (1.0 - math.cos(theta)) * (kx @ kx)


def transform(rot: Optional[np.ndarray] = None, trans=(0.0, 0.0, 0.0)) -> np.ndarray:
    out = np.eye(4)
    if rot is not None:
        out[:3, :3] = rot
    out[:3, 3] = np.asarray(trans, dtype=float)
    return out


def invert(t: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    rt = t[:3, :3].T
    out[:3, :3] = rt
    out[:3, 3] = -rt @ t[:3, 3]
    return out


# ---------------------------------------------------------------------------
# Reading Viam's dicts
# ---------------------------------------------------------------------------
def _num(d: Mapping, *keys: str, default: float = 0.0) -> float:
    """First of ``keys`` present in ``d``, any case (``X`` or ``x``)."""
    if not isinstance(d, Mapping):
        return default
    lowered = {str(k).lower(): v for k, v in d.items()}
    for key in keys:
        v = lowered.get(key.lower())
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                return default
    return default


def _vec(d: Optional[Mapping], scale: float = 1.0) -> np.ndarray:
    if not isinstance(d, Mapping):
        return np.zeros(3)
    return np.array([_num(d, "x"), _num(d, "y"), _num(d, "z")]) * scale


def pose_matrix(pose: Optional[Mapping]) -> np.ndarray:
    """A ``common.v1.Pose`` dict (millimeters, orientation vector in degrees)."""
    if not isinstance(pose, Mapping):
        return np.eye(4)
    ox, oy, oz = (
        _num(pose, "oX", "o_x"),
        _num(pose, "oY", "o_y"),
        _num(pose, "oZ", "o_z"),
    )
    if ox == 0.0 and oy == 0.0 and oz == 0.0:
        oz = 1.0
    rot = ov_matrix(ox, oy, oz, math.radians(_num(pose, "theta")))
    return transform(rot, _vec(pose, MM))


def _link_pose_matrix(pose: Optional[Mapping]) -> np.ndarray:
    """A ``KinematicLink.pose`` (``LinkPose``): millimeters, angles in degrees."""
    if not isinstance(pose, Mapping):
        return np.eye(4)
    rot = np.eye(3)
    if isinstance(pose.get("quaternion"), Mapping):
        q = pose["quaternion"]
        rot = quat_matrix(
            _num(q, "w", default=1.0), _num(q, "x"), _num(q, "y"), _num(q, "z")
        )
    elif isinstance(pose.get("orientationVector"), Mapping) or isinstance(
        pose.get("orientation_vector"), Mapping
    ):
        o = pose.get("orientationVector") or pose.get("orientation_vector")
        rot = ov_matrix(
            _num(o, "oX", "o_x"),
            _num(o, "oY", "o_y"),
            _num(o, "oZ", "o_z", default=1.0),
            math.radians(_num(o, "theta")),
        )
    elif isinstance(pose.get("eulerAngles"), Mapping) or isinstance(
        pose.get("euler_angles"), Mapping
    ):
        e = pose.get("eulerAngles") or pose.get("euler_angles")
        rot = euler_matrix(
            math.radians(_num(e, "roll")),
            math.radians(_num(e, "pitch")),
            math.radians(_num(e, "yaw")),
        )
    elif isinstance(pose.get("axisAngles"), Mapping) or isinstance(
        pose.get("axis_angles"), Mapping
    ):
        a = pose.get("axisAngles") or pose.get("axis_angles")
        rot = axis_angle_matrix(
            _num(a, "rx"), _num(a, "ry"), _num(a, "rz"), math.radians(_num(a, "theta"))
        )
    return transform(rot, _vec(pose.get("translation"), MM))


def _sva_orientation(o: Optional[Mapping]) -> np.ndarray:
    """An SVA ``orientation`` (``{"type": ..., "value": {...}}``)."""
    if not isinstance(o, Mapping):
        return np.eye(3)
    kind = str(o.get("type") or "").lower()
    v = o.get("value") if isinstance(o.get("value"), Mapping) else {}
    if kind == "euler_angles":
        return euler_matrix(_num(v, "roll"), _num(v, "pitch"), _num(v, "yaw"))
    if kind == "quaternion":
        return quat_matrix(
            _num(v, "w", default=1.0), _num(v, "x"), _num(v, "y"), _num(v, "z")
        )
    if kind in ("ov_degrees", "ov_radians"):
        th = _num(v, "th", "theta")
        return ov_matrix(
            _num(v, "x"),
            _num(v, "y"),
            _num(v, "z", default=1.0),
            math.radians(th) if kind == "ov_degrees" else th,
        )
    if kind == "axis_angles":
        return axis_angle_matrix(
            _num(v, "x"), _num(v, "y"), _num(v, "z"), _num(v, "th", "theta")
        )
    return np.eye(3)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Shape:
    """A collision shape: a box, sphere or capsule, posed by ``pose`` (4x4, meters).

    ``size`` is the box's full (x, y, z), the sphere's (r,), or the capsule's
    (r, length) with length end to end along its z axis.
    """

    kind: str
    pose: np.ndarray
    size: Tuple[float, ...]
    label: str = ""

    def moved(self, by: np.ndarray, label: Optional[str] = None) -> "Shape":
        return Shape(
            self.kind, by @ self.pose, self.size, self.label if label is None else label
        )


def shape_from_geometry(g: Optional[Mapping], label: str = "") -> Optional[Shape]:
    """A ``common.v1.Geometry`` dict; a mesh or point cloud is not read."""
    if not isinstance(g, Mapping):
        return None
    pose = pose_matrix(g.get("center"))
    name = str(g.get("label") or label)
    if isinstance(g.get("box"), Mapping):
        dims = _vec(g["box"].get("dimsMm") or g["box"].get("dims_mm"), MM)
        if np.all(dims > 0):
            return Shape("box", pose, tuple(float(d) for d in dims), name)
    elif isinstance(g.get("sphere"), Mapping):
        r = _num(g["sphere"], "radiusMm", "radius_mm") * MM
        if r > 0:
            return Shape("sphere", pose, (r,), name)
    elif isinstance(g.get("capsule"), Mapping):
        r = _num(g["capsule"], "radiusMm", "radius_mm") * MM
        length = _num(g["capsule"], "lengthMm", "length_mm") * MM
        if r > 0:
            return Shape("capsule", pose, (r, max(length, 2.0 * r)), name)
    return None


def _shape_from_sva(g: Optional[Mapping], label: str) -> Optional[Shape]:
    if not isinstance(g, Mapping):
        return None
    kind = str(g.get("type") or "").lower()
    pose = transform(
        _sva_orientation(g.get("orientation")), _vec(g.get("translation"), MM)
    )
    name = str(g.get("Label") or g.get("label") or label)
    if kind == "box":
        dims = np.array([_num(g, "x"), _num(g, "y"), _num(g, "z")]) * MM
        if np.all(dims > 0):
            return Shape("box", pose, tuple(float(d) for d in dims), name)
    elif kind == "sphere":
        r = _num(g, "r") * MM
        if r > 0:
            return Shape("sphere", pose, (r,), name)
    elif kind == "capsule":
        r, length = _num(g, "r") * MM, _num(g, "l") * MM
        if r > 0:
            return Shape("capsule", pose, (r, max(length, 2.0 * r)), name)
    return None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
_REVOLUTE = ("revolute", "continuous", "joint_type_revolute", "joint_type_continuous")
_PRISMATIC = ("prismatic", "joint_type_prismatic")


@dataclass
class _Link:
    id: str
    parent: str
    pose: np.ndarray
    shapes: List[Shape] = field(default_factory=list)


@dataclass
class _Joint:
    id: str
    parent: str
    kind: str  # "revolute" or "prismatic"
    axis: np.ndarray
    mimic: Optional[Tuple[str, float, float]] = None  # (joint, multiplier, offset)


class KinematicModel:
    """One component's links and joints, posed from its joint inputs."""

    def __init__(
        self,
        name: str,
        links: Sequence[_Link],
        joints: Sequence[_Joint],
        output: str = "",
    ):
        self.name = name
        self.links = {link.id: link for link in links}
        self.joints = {joint.id: joint for joint in joints}
        self._order = [link.id for link in links] + [joint.id for joint in joints]
        self.output = output if output in self._nodes() else self._leaf()
        self.dof = self._dof_order()

    # -- structure --
    def _nodes(self) -> Dict[str, str]:
        out = {k: v.parent for k, v in self.links.items()}
        out.update({k: v.parent for k, v in self.joints.items()})
        return out

    def _leaf(self) -> str:
        nodes = self._nodes()
        parents = set(nodes.values())
        leaves = [n for n in self._order if n not in parents and n in self.links]
        if not leaves:
            leaves = [n for n in self._order if n not in parents]
        return leaves[-1] if leaves else ""

    def _path(self, node: str) -> List[str]:
        """``node`` and its ancestors, root first."""
        nodes = self._nodes()
        out: List[str] = []
        seen = set()
        while node in nodes and node not in seen:
            seen.add(node)
            out.append(node)
            node = nodes[node]
        return out[::-1]

    def _dof_order(self) -> List[str]:
        """Inputs in the order viam-server takes them: root to output, then the rest."""
        moving = [j for j in self.joints.values() if j.mimic is None]
        on_chain = [
            n
            for n in self._path(self.output)
            if n in self.joints and self.joints[n].mimic is None
        ]
        rest = [j.id for j in moving if j.id not in on_chain]
        return on_chain + rest

    @property
    def has_joints(self) -> bool:
        return bool(self.dof)

    # -- posing --
    def _values(self, inputs: Optional[Sequence[float]]) -> Dict[str, float]:
        vals = list(inputs or [])
        out = {
            j: (float(vals[i]) if i < len(vals) else 0.0)
            for i, j in enumerate(self.dof)
        }
        for j in self.joints.values():
            if j.mimic is not None:
                src, mult, off = j.mimic
                out[j.id] = mult * out.get(src, 0.0) + off
        return out

    def _local(self, node: str, values: Mapping[str, float]) -> np.ndarray:
        if node in self.links:
            return self.links[node].pose
        joint = self.joints[node]
        q = values.get(node, 0.0)
        if joint.kind == "prismatic":
            return transform(None, joint.axis * (q * MM))
        return transform(axis_angle_matrix(*joint.axis, math.radians(q)))

    def poses(self, inputs: Optional[Sequence[float]] = None) -> Dict[str, np.ndarray]:
        """Every link's and joint's frame in the model's origin frame."""
        values = self._values(inputs)
        nodes = self._nodes()
        out: Dict[str, np.ndarray] = {}

        def at(node: str, depth: int = 0) -> np.ndarray:
            if node in out:
                return out[node]
            if node not in nodes or depth > 256:
                return np.eye(4)
            out[node] = at(nodes[node], depth + 1) @ self._local(node, values)
            return out[node]

        for node in self._order:
            at(node)
        return out

    def end(self, inputs: Optional[Sequence[float]] = None) -> np.ndarray:
        """The output frame in the model's origin frame."""
        if not self.output:
            return np.eye(4)
        return self.poses(inputs).get(self.output, np.eye(4))

    def shapes(self, inputs: Optional[Sequence[float]] = None) -> List[Shape]:
        """Each link's collision shapes, where the link starts, in the origin frame."""
        poses = self.poses(inputs)
        out: List[Shape] = []
        for link in self.links.values():
            start = poses.get(link.parent, np.eye(4))
            out.extend(s.moved(start) for s in link.shapes)
        return out


def model_from_proto(d: Optional[Mapping], name: str = "") -> Optional[KinematicModel]:
    """A ``KinematicModel`` message as a dict (``MessageToDict``)."""
    if not isinstance(d, Mapping) or not d.get("links"):
        return None
    links = []
    for raw in d.get("links") or []:
        lid = str(raw.get("id") or "")
        if not lid:
            continue
        shapes = [
            s
            for s in (shape_from_geometry(g, lid) for g in raw.get("collision") or [])
            if s
        ]
        links.append(
            _Link(
                lid,
                str(raw.get("parent") or ""),
                _link_pose_matrix(raw.get("pose")),
                shapes,
            )
        )
    joints = []
    for raw in d.get("joints") or []:
        jid = str(raw.get("id") or "")
        kind = str(raw.get("type") or "").lower()
        if not jid:
            continue
        mimic = raw.get("mimic")
        mimic_t = None
        if isinstance(mimic, Mapping) and mimic.get("joint"):
            mimic_t = (
                str(mimic["joint"]),
                _num(mimic, "multiplier", default=1.0),
                _num(mimic, "offset"),
            )
        joints.append(
            _Joint(
                jid,
                str(raw.get("parent") or ""),
                "prismatic" if kind in _PRISMATIC else "revolute",
                _unit(_vec(raw.get("axis"))),
                mimic_t,
            )
        )
    outputs = [str(o) for o in d.get("outputFrames") or d.get("output_frames") or []]
    return KinematicModel(
        str(d.get("name") or name), links, joints, outputs[0] if outputs else ""
    )


def model_from_sva(d: Optional[Mapping], name: str = "") -> Optional[KinematicModel]:
    """The ``kinematics`` JSON of an SVA model (what servers without ``model`` send)."""
    if not isinstance(d, Mapping) or not d.get("links"):
        return None
    if str(d.get("kinematic_param_type") or "SVA").upper() != "SVA":
        return None
    links = []
    for raw in d.get("links") or []:
        lid = str(raw.get("id") or "")
        if not lid:
            continue
        pose = transform(
            _sva_orientation(raw.get("orientation")), _vec(raw.get("translation"), MM)
        )
        shape = _shape_from_sva(raw.get("geometry"), lid)
        links.append(
            _Link(lid, str(raw.get("parent") or ""), pose, [shape] if shape else [])
        )
    joints = []
    for raw in d.get("joints") or []:
        jid = str(raw.get("id") or "")
        kind = str(raw.get("type") or "").lower()
        if not jid:
            continue
        joints.append(
            _Joint(
                jid,
                str(raw.get("parent") or ""),
                "prismatic" if kind in _PRISMATIC else "revolute",
                _unit(_vec(raw.get("axis"))),
            )
        )
    outputs = [str(o) for o in d.get("output_frames") or []]
    return KinematicModel(
        str(d.get("name") or name), links, joints, outputs[0] if outputs else ""
    )


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def model_from_frame_config(cfg: Mapping, name: str = "") -> Optional[KinematicModel]:
    """The model in one ``FrameSystemConfig`` dict: ``model`` first, else ``kinematics``."""
    model = model_from_proto(cfg.get("model"), name)
    if model is None:
        model = model_from_sva(cfg.get("kinematics"), name)
    return model


def as_dict(message: Any) -> Dict[str, Any]:
    """A protobuf message (or a dict already) as a camelCase dict."""
    if isinstance(message, Mapping):
        return dict(message)
    from google.protobuf.json_format import MessageToDict

    return MessageToDict(message)
