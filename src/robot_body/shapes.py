"""What the robot's shapes cover: points inside them, and their outline on the floor."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .kinematics import Shape

_CIRCLE = 16  # sides of the polygon that stands in for a round outline


def z_range(shape: Shape) -> Tuple[float, float]:
    """Lowest and highest point of ``shape``."""
    rot, center = shape.pose[:3, :3], shape.pose[:3, 3]
    if shape.kind == "box":
        half = np.asarray(shape.size) / 2.0
        reach = float(np.abs(rot[2, :]) @ half)
        return float(center[2]) - reach, float(center[2]) + reach
    if shape.kind == "sphere":
        r = shape.size[0]
        return float(center[2]) - r, float(center[2]) + r
    if shape.kind == "capsule":
        r, length = shape.size
        a, b = _capsule_ends(shape)
        return min(a[2], b[2]) - r, max(a[2], b[2]) + r
    return float(center[2]), float(center[2])


def _capsule_ends(shape: Shape) -> Tuple[np.ndarray, np.ndarray]:
    r, length = shape.size
    half = max(0.0, length / 2.0 - r)
    axis = shape.pose[:3, 2]
    center = shape.pose[:3, 3]
    return center - axis * half, center + axis * half


def outline(shape: Shape, pad: float = 0.0) -> np.ndarray:
    """The shape seen from above: a convex polygon (K, 2), counterclockwise."""
    rot, center = shape.pose[:3, :3], shape.pose[:3, 3]
    if shape.kind == "box":
        half = np.asarray(shape.size) / 2.0
        corners = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=float,
        )
        pts = (corners * half) @ rot.T + center
        return _pad(hull(pts[:, :2]), pad)
    ring = np.array(
        [
            [math.cos(a), math.sin(a)]
            for a in np.linspace(0.0, 2.0 * math.pi, _CIRCLE, endpoint=False)
        ]
    )
    # A polygon inside the circle; push it out so the circle fits inside.
    grow = 1.0 / math.cos(math.pi / _CIRCLE)
    if shape.kind == "sphere":
        return ring * (shape.size[0] * grow + pad) + center[:2]
    if shape.kind == "capsule":
        r = shape.size[0] * grow + pad
        a, b = _capsule_ends(shape)
        return hull(np.vstack([ring * r + a[:2], ring * r + b[:2]]))
    return np.array([center[:2]])


def _pad(poly: np.ndarray, pad: float) -> np.ndarray:
    """Grow a convex polygon by ``pad`` (corners rounded off as squares, so it covers)."""
    if pad <= 0.0 or len(poly) < 3:
        return poly
    pts = np.vstack([poly + [dx, dy] for dx in (-pad, pad) for dy in (-pad, pad)])
    return hull(pts)


def hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points, counterclockwise (monotone chain)."""
    pts = np.unique(np.round(np.asarray(points, dtype=float), 9), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        out: List[np.ndarray] = []
        for p in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    lower = half(pts)
    upper = half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _cross(o, a, b) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def contains(
    shapes: Sequence[Shape], points: np.ndarray, pad: float = 0.0
) -> np.ndarray:
    """Which of ``points`` (N, 3) fall inside any of ``shapes``, grown by ``pad``."""
    pts = np.asarray(points, dtype=float)
    inside = np.zeros(len(pts), dtype=bool)
    if len(pts) == 0:
        return inside
    for shape in shapes:
        rot, center = shape.pose[:3, :3], shape.pose[:3, 3]
        rel = pts - center
        if shape.kind == "box":
            half = np.asarray(shape.size) / 2.0 + pad
            # Cheap reject first: farther than the box's half diagonal.
            near = np.einsum("ij,ij->i", rel, rel) <= float(half @ half)
            if not near.any():
                continue
            local = rel[near] @ rot
            hit = np.all(np.abs(local) <= half, axis=1)
            idx = np.flatnonzero(near)[hit]
            inside[idx] = True
        elif shape.kind == "sphere":
            r = shape.size[0] + pad
            inside |= np.einsum("ij,ij->i", rel, rel) <= r * r
        elif shape.kind == "capsule":
            r = shape.size[0] + pad
            a, b = _capsule_ends(shape)
            ab = b - a
            denom = float(ab @ ab)
            t = (
                np.zeros(len(pts))
                if denom < 1e-12
                else np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
            )
            closest = a + t[:, None] * ab
            d = pts - closest
            inside |= np.einsum("ij,ij->i", d, d) <= r * r
    return inside


def outlines_in_band(
    shapes: Sequence[Shape], z_lo: float, z_hi: float, pad: float = 0.0
) -> List[Tuple[Shape, np.ndarray]]:
    """Outlines of the shapes that reach into heights ``z_lo``..``z_hi``."""
    out = []
    for shape in shapes:
        lo, hi = z_range(shape)
        if hi + pad >= z_lo and lo - pad <= z_hi:
            out.append((shape, outline(shape, pad)))
    return out


def reach(polys: Sequence[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    """``(x_min, x_max, y_min, y_max)`` over all polygons."""
    if not polys:
        return None
    pts = np.vstack(polys)
    return (
        float(pts[:, 0].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].min()),
        float(pts[:, 1].max()),
    )


def small_clusters(
    points: np.ndarray, *, link_m: float, max_points: int, max_size_m: float
) -> np.ndarray:
    """Which of ``points`` (N, 3) belong to a small, sparse cluster.

    Points within ``link_m`` of each other are one cluster. A cluster counts
    when it has at most ``max_points`` points and no two of them are more
    than ``max_size_m`` apart: a cord or a cable, not a chair's back or a
    person, which a lidar this close returns dozens of points from.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    small = np.zeros(n, dtype=bool)
    if n == 0:
        return small
    label = np.full(n, -1)
    group = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        label[i] = group
        stack = [i]
        while stack:
            j = stack.pop()
            near = np.flatnonzero(
                (label < 0)
                & (np.einsum("ij,ij->i", pts - pts[j], pts - pts[j]) <= link_m**2)
            )
            label[near] = group
            stack.extend(near.tolist())
        group += 1
    for g in range(group):
        members = np.flatnonzero(label == g)
        if len(members) > max_points:
            continue
        cl = pts[members]
        diff = cl[:, None, :] - cl[None, :, :]
        if float(np.sqrt((diff**2).sum(-1)).max()) <= max_size_m:
            small[members] = True
    return small
