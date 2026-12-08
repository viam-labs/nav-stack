"""The robot's body, kept posed from its joints while the module runs.

One tracker per base, shared by the services in this module (SLAM attaches
its filter to the lidars, navigation's guard reads its parts). It reads the
frame system once, then each component with joints (arms through
``get_joint_positions``, gantries through ``get_position``) a few times a
second, and keeps the latest body as an immutable snapshot that any thread
may read.

A robot with nothing hanging from its base but frames without a shape costs
nothing: no joints are read and the snapshot is empty.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .frames import FrameTree
from .kinematics import Shape, invert, pose_matrix
from .shapes import contains, outline, small_clusters, z_range

LOGGER = logging.getLogger(__name__)

# Joint values (degrees or millimeters) that changed less than this are noise.
_STILL = 0.5
# A frame-system pose this far from viam-server's own is worth a warning.
_VERIFY_WARN_MM = 20.0
# Read the frame system again this often: a gripper added to the config
# does not reconfigure navigation.
_RELOAD_S = 60.0
# A component whose joints fail this many reads in a row is asked again only
# every ``_RETRY_S``; its last pose stands meanwhile.
_FAILS_BEFORE_BACKOFF = 3
_RETRY_S = 10.0


@dataclass(frozen=True)
class BodySettings:
    enabled: bool = True
    rate_hz: float = 5.0
    # Returns this close to a part are the robot seeing itself.
    filter_margin_m: float = 0.04
    # Frames whose shapes are not part of the body (a geometry that is wrong).
    exclude: Tuple[str, ...] = ()
    # Cords and cables hanging off an arm, slack and moving: a cluster this
    # close to a part (past ``filter_margin_m``) of at most this many
    # returns, no wider than this, is the robot too. On G2-Genie its cords
    # gave 1-3 returns 4-10 cm from the arm, at most 2.1 cm across; a chair's
    # back or a person there gives dozens. 0 turns it off.
    cord_reach_m: float = 0.15
    cord_max_points: int = 4
    cord_max_size_m: float = 0.04

    @classmethod
    def from_attrs(cls, attrs: Mapping) -> "BodySettings":
        raw = attrs.get("robot_body", True) if isinstance(attrs, Mapping) else True
        if isinstance(raw, bool):
            return cls(enabled=raw)
        if not isinstance(raw, Mapping):
            raise ValueError("robot_body must be true, false or an object")
        rate = float(raw.get("rate_hz", cls.rate_hz))
        margin = float(raw.get("filter_margin_m", cls.filter_margin_m))
        cord_reach = float(raw.get("cord_reach_m", cls.cord_reach_m))
        cord_points = int(raw.get("cord_max_points", cls.cord_max_points))
        cord_size = float(raw.get("cord_max_size_m", cls.cord_max_size_m))
        exclude = raw.get("exclude") or []
        if cord_reach < 0.0 or cord_points < 0 or cord_size < 0.0:
            raise ValueError("robot_body cord settings must not be negative")
        if rate <= 0.0:
            raise ValueError("robot_body.rate_hz must be positive")
        if margin < 0.0:
            raise ValueError("robot_body.filter_margin_m must not be negative")
        if not isinstance(exclude, (list, tuple)):
            raise ValueError("robot_body.exclude must be a list of frame names")
        return cls(
            enabled=bool(raw.get("enabled", True)),
            rate_hz=rate,
            filter_margin_m=margin,
            exclude=tuple(str(x) for x in exclude),
            cord_reach_m=cord_reach,
            cord_max_points=cord_points,
            cord_max_size_m=cord_size,
        )


@dataclass(frozen=True)
class Part:
    """What one group of the body covers seen from above, in base_link.

    A group is a component with joints and everything mounted on it (an arm
    with its gripper and hand camera), or one fixed attachment.
    """

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float


@dataclass(frozen=True)
class BodySnapshot:
    at: float = 0.0  # time.monotonic() of the joint read
    shapes: Tuple[Shape, ...] = ()  # base_link; the base's own box left out
    groups: Tuple[str, ...] = ()  # per shape
    parts: Tuple[Part, ...] = ()
    inputs: Mapping[str, Tuple[float, ...]] = field(default_factory=dict)
    moving: bool = False
    version: int = 0


def group_of(tree: FrameTree, frame: str) -> str:
    """The component with joints that carries ``frame``, else ``frame`` itself.

    A shape on a component that hangs from a moving one (a gripper on an arm)
    goes with the nearest of them; a link of a moving component goes with it.
    """
    for name in tree.chain(frame):
        if tree.frames[name].moves:
            return name
    return frame


def build_snapshot(
    tree: FrameTree,
    base: str,
    inputs: Mapping[str, Sequence[float]],
    *,
    exclude: Sequence[str] = (),
    previous: Optional[BodySnapshot] = None,
    at: Optional[float] = None,
) -> BodySnapshot:
    shapes: List[Shape] = []
    groups: List[str] = []
    for shape in tree.shapes_in(base, inputs, include_root=False):
        frame = shape.label.split(":", 1)[0]
        if frame in exclude:
            continue
        shapes.append(shape)
        groups.append(group_of(tree, frame))
    parts = []
    for name in dict.fromkeys(groups):
        polys = [outline(s) for s, g in zip(shapes, groups) if g == name]
        zs = [z_range(s) for s, g in zip(shapes, groups) if g == name]
        pts = np.vstack(polys)
        parts.append(
            Part(
                name,
                float(pts[:, 0].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].min()),
                float(pts[:, 1].max()),
                min(z[0] for z in zs),
                max(z[1] for z in zs),
            )
        )
    frozen = {k: tuple(float(v) for v in vals) for k, vals in inputs.items()}
    moving = False
    if previous is not None:
        for k, vals in frozen.items():
            old = previous.inputs.get(k)
            if old is None or len(old) != len(vals):
                moving = previous.version > 0
                continue
            if any(abs(a - b) > _STILL for a, b in zip(vals, old)):
                moving = True
    return BodySnapshot(
        at=time.monotonic() if at is None else at,
        shapes=tuple(shapes),
        groups=tuple(groups),
        parts=tuple(parts),
        inputs=frozen,
        moving=moving,
        version=(previous.version + 1) if previous is not None else 1,
    )


class BodyTracker:
    """Keeps one base's body posed from its joints (see module docstring)."""

    def __init__(
        self,
        base: str,
        settings: BodySettings,
        *,
        logger: Optional[Callable[[str], None]] = None,
    ):
        self.base = base
        self.settings = settings
        self._log = logger or LOGGER.info
        self._snapshot = BodySnapshot()
        self._previous = BodySnapshot()
        self._tree: Optional[FrameTree] = None
        self._readers: Dict[str, Tuple[Callable[[], Any], str]] = {}
        self._unread: List[str] = []
        self._retry_at: Dict[str, float] = {}
        self._task: Optional[asyncio.Task] = None
        self._lock = threading.Lock()
        self._failures: Dict[str, int] = {}
        self._last_error = ""
        # The posed body against viam-server's GetPose: pending, ok, off (a
        # frame more than ``_VERIFY_WARN_MM`` away) or unavailable (and why).
        self._pose_check: Dict[str, Any] = {"state": "pending"}
        self._pose_check_at = 0.0
        self._loaded_at = 0.0
        self._fs_signature = ""
        self.dropped = 0  # returns removed as the robot seeing itself
        self.cords_dropped = 0  # of those, small clusters taken for cords

    # -- reading ------------------------------------------------------------
    @property
    def snapshot(self) -> BodySnapshot:
        return self._snapshot

    @property
    def version(self) -> int:
        return self._snapshot.version

    def parts(self) -> Tuple[Part, ...]:
        return self._snapshot.parts

    def self_returns(self, points: np.ndarray) -> np.ndarray:
        """Which of ``points`` (N, 3, base_link) are the robot seeing itself.

        While a joint moves, a scan may be from just before or after the
        joints were read: both the latest and the one before count.
        """
        snap = self._snapshot
        pts = np.asarray(points, dtype=float)
        if not snap.shapes or pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
            return np.zeros(len(pts), dtype=bool)
        shapes: Sequence[Shape] = snap.shapes
        if snap.moving and self._previous.shapes:
            shapes = tuple(snap.shapes) + tuple(self._previous.shapes)
        xyz = pts[:, :3]
        mask = contains(shapes, xyz, pad=self.settings.filter_margin_m)
        cords = self._cords(xyz, shapes, mask)
        if cords is not None:
            mask |= cords
            self.cords_dropped += int(cords.sum())
        self.dropped += int(mask.sum())
        return mask

    # Past this many returns near the parts, something big is beside the
    # robot (a wall, a person): no cord is looked for in it.
    _CORD_CANDIDATES_MAX = 400
    # Returns this close together are one cord.
    _CORD_LINK_M = 0.03

    def _cords(self, xyz: np.ndarray, shapes: Sequence[Shape], own: np.ndarray):
        """Small, sparse clusters just past the margin: cords hanging off a part."""
        st = self.settings
        if st.cord_reach_m <= st.filter_margin_m or st.cord_max_points <= 0:
            return None
        near = contains(shapes, xyz, pad=st.cord_reach_m) & ~own
        idx = np.flatnonzero(near)
        if idx.size == 0 or idx.size > self._CORD_CANDIDATES_MAX:
            return None
        small = small_clusters(
            xyz[idx],
            link_m=self._CORD_LINK_M,
            max_points=st.cord_max_points,
            max_size_m=st.cord_max_size_m,
        )
        out = np.zeros(len(xyz), dtype=bool)
        out[idx[small]] = True
        return out

    def status(self) -> Dict[str, Any]:
        snap = self._snapshot
        tree = self._tree
        out: Dict[str, Any] = {
            "base": self.base,
            "enabled": self.settings.enabled,
            "frames": len(tree.body(self.base)) if tree else 0,
            "moving_frames": sorted(self._readers) + sorted(self._unread),
            "unread_frames": sorted(self._unread)
            + sorted(
                n for n, k in self._failures.items() if k >= _FAILS_BEFORE_BACKOFF
            ),
            "shapes": len(snap.shapes),
            "parts": [
                {
                    "name": p.name,
                    "x": [round(p.x_min, 3), round(p.x_max, 3)],
                    "y": [round(p.y_min, 3), round(p.y_max, 3)],
                    "z": [round(p.z_min, 3), round(p.z_max, 3)],
                }
                for p in snap.parts
            ],
            "moving": snap.moving,
            "age_s": round(time.monotonic() - snap.at, 2) if snap.at else None,
            "self_returns_dropped": self.dropped,
            "cord_returns_dropped": self.cords_dropped,
        }
        if self._readers:
            out["pose_check"] = dict(self._pose_check)
        if self._last_error:
            out["last_error"] = self._last_error
        return out

    # -- running ------------------------------------------------------------
    def start(
        self, robot: Any, loop: Optional[asyncio.AbstractEventLoop] = None
    ) -> None:
        if self._task is not None and not self._task.done():
            return
        loop = loop or asyncio.get_event_loop()
        self._task = loop.create_task(self._run(robot))

    def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()

    async def _run(self, robot: Any) -> None:
        period = 1.0 / max(0.1, float(self.settings.rate_hz))
        while True:
            try:
                now = time.monotonic()
                if self._tree is None or now - self._loaded_at >= _RELOAD_S:
                    await self._load(robot)
                if self._tree is not None:
                    await self._refresh()
                    if self._pose_check.get("state") in ("pending", "unavailable") and (
                        time.monotonic() - self._pose_check_at >= _RELOAD_S
                    ):
                        await self._check_against_viam(robot)
                if self._tree is not None and not self._readers:
                    # Nothing moves: the body only changes with the config.
                    await asyncio.sleep(_RELOAD_S)
                    continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the last body
                self._note_error(f"robot body: {_describe(exc)}")
            await asyncio.sleep(period)

    async def _load(self, robot: Any) -> None:
        from ..viam_frames import fetch_frame_system_config

        configs = await fetch_frame_system_config(robot)
        self._loaded_at = time.monotonic()
        # viam-server lists the frames in no fixed order: compare them sorted.
        signature = repr(sorted(str(c) for c in configs))
        if signature == self._fs_signature and self._tree is not None:
            return
        tree = FrameTree.from_configs(configs)
        if self.base not in tree.frames:
            self._tree = None
            self._fs_signature = signature
            self._note_error(
                f"robot body: no frame named {self.base!r} in the frame system"
            )
            return
        body = tree.body(self.base)
        moving = [n for n in tree.moving(body) if _moves_a_shape(tree, n, body)]
        readers, unread = await _joint_readers(robot, moving)
        self._tree = tree
        self._fs_signature = signature
        self._readers = readers
        self._unread = unread
        self._failures.clear()
        self._retry_at.clear()
        shaped = [n for n in body if tree.frames[n].shapes or tree.frames[n].model]
        self._log(
            f"robot body: {len(body)} frames hang from {self.base!r}, {len(shaped)} with a shape; "
            f"joints read from {sorted(readers) or 'none'}"
            + (f"; not readable, posed at zero: {sorted(unread)}" if unread else "")
        )
        await self._refresh()
        await self._check_against_viam(robot)

    async def _refresh(self) -> None:
        tree = self._tree
        if tree is None:
            return
        inputs: Dict[str, Sequence[float]] = dict(self._snapshot.inputs)
        now = time.monotonic()
        due = {
            n: r for n, r in self._readers.items() if self._retry_at.get(n, 0.0) <= now
        }

        async def read(name: str, fn: Callable[[], Any]):
            try:
                vals = await asyncio.wait_for(fn(), timeout=1.0)
                return name, [float(v) for v in vals], None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                return name, None, exc

        results = await asyncio.gather(*(read(n, fn) for n, (fn, _unit) in due.items()))
        for name, vals, exc in results:
            if vals is not None:
                model = tree.frames[name].model
                if self._readers[name][1] == "rad" and model is not None:
                    vals = _radians_to_model_units(model, vals)
                inputs[name] = vals
                self._retry_at.pop(name, None)
                if self._failures.pop(name, 0) >= _FAILS_BEFORE_BACKOFF:
                    self._log(f"robot body: reading {name!r} again")
            else:
                n = self._failures.get(name, 0) + 1
                self._failures[name] = n
                if n >= _FAILS_BEFORE_BACKOFF:
                    # Down or not implemented: ask again now and then, not 5 times a second.
                    self._retry_at[name] = now + _RETRY_S
                if n == _FAILS_BEFORE_BACKOFF:
                    self._note_error(
                        f"robot body: cannot read {name!r} ({_describe(exc)}); "
                        "keeping its last pose"
                    )
        snap = build_snapshot(
            tree,
            self.base,
            inputs,
            exclude=self.settings.exclude,
            previous=self._snapshot,
        )
        with self._lock:
            self._previous = self._snapshot
            self._snapshot = snap
        if self._last_error and not any(
            k >= _FAILS_BEFORE_BACKOFF for k in self._failures.values()
        ):
            # Read again, every joint: what went wrong is over.
            self._log(f"robot body: recovered from {self._last_error!r}")
            self._last_error = ""

    async def _check_against_viam(self, robot: Any) -> None:
        """Compare each moving frame with viam-server's own pose of it.

        Done once the joints are still; tried again a minute later when it
        could not be (an older server without GetPose, a lost connection).
        """
        tree = self._tree
        self._pose_check_at = time.monotonic()
        if tree is None or not self._readers:
            return
        if not hasattr(robot, "get_pose"):
            self._pose_check = {
                "state": "unavailable",
                "detail": "no GetPose in this SDK",
            }
            return
        snap = self._snapshot
        if snap.moving:
            self._pose_check = {"state": "pending", "detail": "joints moving"}
            return
        inputs = dict(snap.inputs)
        solved = tree.solve(inputs)
        errors: Dict[str, float] = {}
        for name in self._readers:
            if name not in inputs:
                continue
            try:
                theirs = await asyncio.wait_for(
                    robot.get_pose(name, self.base), timeout=2.0
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - older servers have no GetPose
                self._pose_check = {"state": "unavailable", "detail": _describe(exc)}
                return
            pose = getattr(theirs, "pose", theirs)
            want = pose_matrix(
                {
                    "x": pose.x,
                    "y": pose.y,
                    "z": pose.z,
                    "oX": pose.o_x,
                    "oY": pose.o_y,
                    "oZ": pose.o_z,
                    "theta": pose.theta,
                }
            )
            mine = invert(solved[self.base]["output"]) @ solved[name]["output"]
            errors[name] = float(np.linalg.norm(mine[:3, 3] - want[:3, 3])) * 1000.0
        if not errors:
            return
        worst_name = max(errors, key=lambda k: errors[k])
        worst = errors[worst_name]
        ok = math.isfinite(worst) and worst <= _VERIFY_WARN_MM
        self._pose_check = {
            "state": "ok" if ok else "off",
            "worst_mm": round(worst, 1),
            "by_frame_mm": {k: round(v, 1) for k, v in errors.items()},
        }
        if ok:
            self._log(
                f"robot body: joints posed to within {worst:.1f} mm of viam-server"
            )
        else:
            LOGGER.warning(
                f"robot body: {worst_name!r} is {worst:.0f} mm from where viam-server "
                "puts it; its shapes may be off"
            )

    def _note_error(self, msg: str) -> None:
        if msg != self._last_error:
            LOGGER.warning(msg)
        self._last_error = msg


def _describe(exc: BaseException) -> str:
    """``StreamTerminatedError: ...``: an error with its kind, for a log line."""
    text = str(exc).strip()
    kind = type(exc).__name__
    return f"{kind}: {text}"[:300] if text else kind


def _moves_a_shape(tree: FrameTree, name: str, body: Sequence[str]) -> bool:
    """Whether ``name``'s joints move anything with a shape.

    A gripper whose fingers have no geometry, with nothing mounted on it,
    moves nothing worth reading.
    """
    frame = tree.frames[name]
    if frame.model is not None and frame.model.shapes():
        return True
    for other in body:
        if other != name and tree.hangs_from(other, name):
            f = tree.frames[other]
            if f.shapes or (f.model is not None and f.model.shapes()):
                return True
    return False


def _radians_to_model_units(model, vals: Sequence[float]) -> List[float]:
    """Inputs as viam-server keeps them (radians) to joint positions (degrees)."""
    out = []
    for i, v in enumerate(vals):
        joint = model.joints.get(model.dof[i]) if i < len(model.dof) else None
        out.append(
            math.degrees(v)
            if joint is not None and joint.kind == "revolute"
            else float(v)
        )
    return out


async def _joint_readers(
    robot: Any, names: Sequence[str]
) -> Tuple[Dict[str, Tuple[Callable[[], Any], str]], List[str]]:
    """How to read each moving frame's joints, and in what unit.

    Arms report joint positions (degrees, millimeters for a slide), gantries
    their axis positions (millimeters), grippers their inputs (radians). Any
    other component with joints is posed at zero.
    """
    if not names:
        return {}, []
    subtypes: Dict[str, str] = {}
    for rn in getattr(robot, "resource_names", None) or []:
        subtypes[str(getattr(rn, "name", ""))] = str(getattr(rn, "subtype", ""))
    readers: Dict[str, Tuple[Callable[[], Any], str]] = {}
    unread: List[str] = []
    for name in names:
        kind = subtypes.get(name, "")
        if kind == "arm":
            from viam.components.arm import Arm

            arm = Arm.from_robot(robot, name)

            async def arm_joints(arm=arm):
                return (await arm.get_joint_positions()).values

            readers[name] = (arm_joints, "deg")
        elif kind == "gantry":
            from viam.components.gantry import Gantry

            gantry = Gantry.from_robot(robot, name)

            async def gantry_lengths(gantry=gantry):
                return await gantry.get_position()

            readers[name] = (gantry_lengths, "mm")
        elif kind == "gripper":
            from viam.components.gripper import Gripper

            gripper = Gripper.from_robot(robot, name)

            async def gripper_inputs(gripper=gripper):
                return await gripper.get_current_inputs()

            readers[name] = (gripper_inputs, "rad")
        else:
            unread.append(name)
    return readers, unread


# ---------------------------------------------------------------------------
# One tracker per base, shared by the services of this module
# ---------------------------------------------------------------------------
_TRACKERS: Dict[str, Tuple[BodyTracker, int]] = {}
_REG_LOCK = threading.Lock()


def acquire(
    base: str,
    settings: BodySettings,
    robot: Any,
    loop: Optional[asyncio.AbstractEventLoop] = None,
    *,
    logger: Optional[Callable[[str], None]] = None,
) -> Optional[BodyTracker]:
    """The tracker for ``base``, started on first use; None when turned off."""
    if not settings.enabled or robot is None:
        return None
    with _REG_LOCK:
        held = _TRACKERS.get(base)
        if held is not None:
            tracker, count = held
            _TRACKERS[base] = (tracker, count + 1)
            return tracker
        tracker = BodyTracker(base, settings, logger=logger)
        _TRACKERS[base] = (tracker, 1)
    tracker.start(robot, loop)
    return tracker


def release(tracker: Optional[BodyTracker]) -> None:
    if tracker is None:
        return
    with _REG_LOCK:
        held = _TRACKERS.get(tracker.base)
        if held is None or held[0] is not tracker:
            tracker.stop()
            return
        count = held[1] - 1
        if count > 0:
            _TRACKERS[tracker.base] = (tracker, count)
            return
        del _TRACKERS[tracker.base]
    tracker.stop()


def get(base: str) -> Optional[BodyTracker]:
    with _REG_LOCK:
        held = _TRACKERS.get(base)
    return held[0] if held else None
