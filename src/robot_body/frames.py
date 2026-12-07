"""The robot's frame system as a tree, posed from its joints.

Built from ``robot.get_frame_system_config()``. The robot's body is the base
and every frame that hangs from it, directly or through others: arms, grippers,
a torso, a head, cameras and lidars, and any fixed attachment configured with a
geometry (a mast, a tray, a bumper). Frames that hang from ``world`` without
going through the base (a camera on the wall, a table entered as an obstacle)
are not part of the robot.

Each frame has an origin, posed in its parent by the frame config. A frame with
a kinematic model (an arm, a gantry) ends at the model's output frame, posed by
its joint inputs, and the frames mounted on it hang from there. A frame's own
geometry sits at its origin.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from .kinematics import (
    KinematicModel,
    Shape,
    as_dict,
    invert,
    model_from_frame_config,
    pose_matrix,
    rot_z,
    shape_from_geometry,
    transform,
)

LOGGER = logging.getLogger(__name__)
WORLD = "world"

# Viam bases are y forward, x right; nav-stack's base_link is x forward, y left.
VIAM_BASE_TO_BASE_LINK = transform(rot_z(-np.pi / 2.0))


@dataclass
class Frame:
    name: str
    parent: str
    origin: np.ndarray  # the frame's origin in its parent's (output) frame
    shapes: List[Shape] = field(default_factory=list)  # at the origin
    model: Optional[KinematicModel] = None

    @property
    def moves(self) -> bool:
        return self.model is not None and self.model.has_joints


class FrameTree:
    def __init__(self, frames: Iterable[Frame]):
        self.frames: Dict[str, Frame] = {f.name: f for f in frames}

    @classmethod
    def from_configs(cls, configs: Sequence[Any]) -> "FrameTree":
        """``FrameSystemConfig`` messages (or their dicts)."""
        frames = []
        for raw in configs:
            d = as_dict(raw)
            part = d.get("frame") or {}
            name = str(part.get("referenceFrame") or part.get("reference_frame") or "")
            if not name:
                continue
            pif = (
                part.get("poseInObserverFrame")
                or part.get("pose_in_observer_frame")
                or {}
            )
            parent = str(
                pif.get("referenceFrame") or pif.get("reference_frame") or WORLD
            )
            shapes = []
            geom = part.get("physicalObject") or part.get("physical_object")
            shape = shape_from_geometry(geom, name)
            if shape is not None:
                shapes.append(shape)
            elif isinstance(geom, Mapping) and geom:
                LOGGER.info(
                    "robot body: %s has a geometry that is not a box, sphere or capsule; left out",
                    name,
                )
            model = model_from_frame_config(d, name)
            frames.append(
                Frame(name, parent, pose_matrix(pif.get("pose")), shapes, model)
            )
        return cls(frames)

    # -- structure --
    def chain(self, name: str) -> List[str]:
        """``name`` and the frames it hangs from, up to ``world``."""
        out: List[str] = []
        while name in self.frames and name not in out:
            out.append(name)
            name = self.frames[name].parent
        return out

    def hangs_from(self, name: str, root: str) -> bool:
        return root in self.chain(name)

    def body(self, root: str) -> List[str]:
        """``root`` and every frame that hangs from it."""
        return [n for n in self.frames if self.hangs_from(n, root)]

    def moving(self, names: Optional[Iterable[str]] = None) -> List[str]:
        """The frames with joints, among ``names`` (default: all)."""
        pool = self.frames if names is None else names
        return [n for n in pool if n in self.frames and self.frames[n].moves]

    def depends_on(self, name: str) -> List[str]:
        """The frames with joints that move ``name``: the ones it hangs from."""
        return [n for n in self.chain(name)[1:] if self.frames[n].moves]

    # -- posing --
    def solve(
        self, inputs: Optional[Mapping[str, Sequence[float]]] = None
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Each frame's ``origin`` and ``output`` in ``world``."""
        inputs = inputs or {}
        out: Dict[str, Dict[str, np.ndarray]] = {}

        def at(name: str, depth: int = 0) -> Dict[str, np.ndarray]:
            if name in out:
                return out[name]
            frame = self.frames.get(name)
            if frame is None or depth > 64:
                eye = np.eye(4)
                return {"origin": eye, "output": eye}
            parent = (
                at(frame.parent, depth + 1)["output"]
                if frame.parent != WORLD
                else np.eye(4)
            )
            origin = parent @ frame.origin
            output = origin
            if frame.model is not None:
                output = origin @ frame.model.end(inputs.get(name))
            out[name] = {"origin": origin, "output": output}
            return out[name]

        for name in self.frames:
            at(name)
        return out

    def pose_in(
        self,
        name: str,
        root: str,
        inputs: Optional[Mapping[str, Sequence[float]]] = None,
        *,
        solved: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        base_link: bool = True,
    ) -> Optional[np.ndarray]:
        """Frame ``name`` (its output) in ``root``; in nav-stack's ``base_link`` axes when ``base_link``."""
        if name not in self.frames or root not in self.frames:
            return None
        solved = solved or self.solve(inputs)
        root_inv = invert(solved[root]["output"])
        pose = root_inv @ solved[name]["output"]
        return VIAM_BASE_TO_BASE_LINK @ pose if base_link else pose

    def shapes_in(
        self,
        root: str,
        inputs: Optional[Mapping[str, Sequence[float]]] = None,
        *,
        include_root: bool = True,
        base_link: bool = True,
    ) -> List[Shape]:
        """Every shape of ``root`` and what hangs from it, in ``root``'s frame."""
        if root not in self.frames:
            return []
        solved = self.solve(inputs)
        to_root = invert(solved[root]["output"])
        if base_link:
            to_root = VIAM_BASE_TO_BASE_LINK @ to_root
        out: List[Shape] = []
        for name in self.body(root):
            if name == root and not include_root:
                continue
            frame = self.frames[name]
            origin = to_root @ solved[name]["origin"]
            out.extend(s.moved(origin, label=name) for s in frame.shapes)
            if frame.model is not None:
                for s in frame.model.shapes(inputs.get(name) if inputs else None):
                    out.append(s.moved(origin, label=f"{name}:{s.label}"))
        return out
