"""Footprint collision guard for a rectangular base.

The last stage of every control tick. Given the nominal twist (pursuit or
DWA), project the *oriented rectangle* along the commanded arc against the
actual obstacles — live lidar returns plus lethal cells of the local costmap
(static map walls, unknown space, persisted scan marks) — and:

1. regulate speed by time-to-collision along the arc (curvature preserved);
2. if the nominal arc is blocked within a short distance, pick the forward
   arc closest to the pursuit target that is collision-free;
3. if nothing forward is free, allow a rotation in place only when the
   rectangle's sweep is free; otherwise stop and report ``blocked``.

It never reverses: backing up is a supervisor recovery, not a reflex.

A base that moves sideways (``crab`` / ``omni``) has its slides checked the
same way: the rectangle is swept along the sideways or diagonal line, speed
is regulated by the free distance along it, and a slide with no room stops.

Obstacles are checked as points against the padded rectangle, so a 0.85 m
doorway is passable for a 0.59 m wide robot as long as the body actually
clears the jambs — no circular approximation of a rectangle.

The body is more than the base when something reaches past it: an arm held
out in front, a gripper, a mast. Those come from ``robot_body`` as parts, a
rectangle each in the base frame, read again whenever the joints move. They
are swept with the base, so the robot does not drive its arm into a wall or a
person, nor turn it through one. A point inside the base is the robot seeing
itself; a point inside a part may be real (under the arm, or in the corner of
its rectangle), so it may be left but not gone deeper into.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ...geom import conversions as conv
from ..motion.base_envelope import (
    ANG_EPS_RAD_S as BASE_ANG_EPS_RAD_S,
)
from ..motion.base_envelope import (
    LIN_EPS_MPS as BASE_LIN_EPS_MPS,
)
from ..motion.base_envelope import (
    keep_arc_inside_envelope,
    twist_reaches_base,
)
from ..planning.costmap import LETHAL
from ..types import Pose2D
from .maneuver import ManeuverRunner

# How much closer the body may get to a point it is already within
# ``min_gap_m`` of (numerical slack only).
TOUCHING_SLACK_M = 0.002


@dataclass(frozen=True)
class GuardConfig:
    length_m: float
    width_m: float
    # Keep-out past the body for planning motion (lidar noise, cell
    # quantisation, localisation). Obstacles already inside this band at the
    # start pose may be passed alongside, but a motion may not bring the body
    # more than ``near_slack_m`` closer to them, nor within ``min_gap_m``.
    padding_m: float = 0.05
    min_gap_m: float = 0.02
    near_slack_m: float = 0.01
    # Speed regulation: allow ``v`` only while the free arc length covers
    # ``v * time_to_collision_s + stop_gap_m``.
    time_to_collision_s: float = 1.2
    stop_gap_m: float = 0.04
    horizon_m: float = 0.8
    step_m: float = 0.025
    rot_step_rad: float = 0.04
    rot_horizon_rad: float = 0.6
    # Keep-out for turning in place (capped by ``padding_m``). A pivot adds
    # no travel error, and the full padding swept by the corners locks the
    # robot facing a leg 20 cm off its nose (no way forward, no turn away).
    rot_padding_m: float = 0.05
    obstacle_radius_m: float = 2.0
    # Alternative forward arcs when the nominal arc is blocked.
    alt_speed_mps: float = 0.13
    alt_min_free_m: float = 0.20
    alt_max_curvature: float = 2.5
    alt_samples: int = 21
    # Base sanitizer: vx < SPIN_VX_FLOOR with |w| > SPIN_W_CAP becomes a spin.
    # Defaults come from ``base_envelope`` so every layer agrees.
    base_spin_vx_floor: float = 0.125  # CRAWL_FLOOR_MPS
    base_spin_w_cap: float = 0.25  # SPIN_W_CAP_RAD_S
    # Car-like base: tightest drivable arc. None = can turn in place.
    min_turn_radius_m: Optional[float] = None
    # Goal tolerances for a reach-pose (parking) maneuver.
    goal_xy_tol_m: float = 0.1
    goal_yaw_tol_rad: float = math.radians(10.0)
    # The base can slide sideways (``crab`` / ``omni``): the maneuver search
    # may use slides, at up to ``max_vel_y``.
    sideways: bool = False
    max_vel_y: float = 0.0


@dataclass
class GuardResult:
    vx: float
    vtheta: float
    state: str  # clear | slow | steer | rotate | blocked | maneuver
    free_m: float
    rotation_blocked: bool
    vy: float = 0.0


def open_corridor_yaw(
    body_xy: np.ndarray,
    *,
    half_length_m: float,
    half_width_m: float,
    prefer_rad: float = 0.0,
    min_travel_m: float = 0.8,
    max_yaw_rad: float = math.pi / 2.0,
    step_rad: float = math.radians(2.0),
    horizon_m: float = 4.0,
) -> Optional[float]:
    """Signed yaw (rad, +CCW) onto a heading whose body corridor is open.

    ``body_xy`` is in the base frame (+X forward, +Y left). A heading is open
    when the nearest return inside the rectangle's width, ahead of the nose,
    leaves at least ``min_travel_m`` of travel. Circular costmap inflation
    misses this: a cart can snake through a gap the inscribed circle cannot.

    Returns the open heading closest to ``prefer_rad`` (the bearing along the
    path), or None when nothing within ``max_yaw_rad`` qualifies. The caller
    yaws in place to that heading, then plans again.
    """
    if half_length_m <= 0.0 or half_width_m <= 0.0 or step_rad <= 0.0:
        return None
    pts = np.asarray(body_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
        return None
    pts = pts[:, :2]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] == 0:
        return None
    n = int(math.floor(float(max_yaw_rad) / step_rad))
    if n < 1:
        return None
    yaws = np.linspace(-n * step_rad, n * step_rad, 2 * n + 1)
    x = pts[:, 0]
    y = pts[:, 1]
    c = np.cos(yaws)[:, None]
    s = np.sin(yaws)[:, None]
    # +yaw is CCW: rotate the cloud by -yaw into the candidate heading frame.
    xr = c * x + s * y
    yr = -s * x + c * y
    in_corr = (
        (xr > half_length_m)
        & (xr < half_length_m + horizon_m)
        & (np.abs(yr) <= half_width_m)
    )
    nearest = np.where(in_corr, xr, np.inf).min(axis=1)
    travel = np.where(np.isfinite(nearest), nearest - half_length_m, horizon_m)
    ok = np.flatnonzero(travel >= min_travel_m)
    if ok.size == 0:
        return None
    err = np.abs(yaws[ok] - float(prefer_rad))
    best = ok[np.lexsort((-travel[ok], err))][0]
    return float(yaws[best])


def scan_to_world_points(
    pose: Pose2D,
    scan: Optional[conv.LaserScan2D],
) -> np.ndarray:
    """Map-frame XY hits from ``scan`` (capture pose when set, else ``pose``)."""
    if scan is None:
        return np.empty((0, 2), dtype=float)
    pts = scan.to_points()
    if not pts.size:
        return np.empty((0, 2), dtype=float)
    ref = scan.capture_pose or pose
    c, s = math.cos(ref.theta), math.sin(ref.theta)
    wx = ref.x + c * pts[:, 0] - s * pts[:, 1]
    wy = ref.y + s * pts[:, 0] + c * pts[:, 1]
    return np.stack([wx, wy], axis=1)


def obstacle_points(
    pose: Pose2D,
    scan: Optional[conv.LaserScan2D],
    local_view,
    *,
    radius_m: float,
    extra: Optional[np.ndarray] = None,
    scan_world_pts: Optional[np.ndarray] = None,
) -> np.ndarray:
    """World-frame obstacle points near ``pose``.

    Live scan returns (exact, current) plus *static* lethal cells of the local
    view (map walls). Persisted scan marks are skipped: they are
    projected with a stale pose, smear walls a cell inward, and in a 0.9 m
    corridor that alone reads as a collision. ``extra`` adds world points
    kept elsewhere (depth obstacles that left the camera's view).

    Pass ``scan_world_pts`` (from :func:`scan_to_world_points`) to reuse a
    tick-local transform instead of rebuilding it on every call.
    """
    chunks = []
    if extra is not None and np.size(extra):
        chunks.append(np.asarray(extra, dtype=float).reshape(-1, 2))
    if scan_world_pts is not None:
        if np.size(scan_world_pts):
            chunks.append(np.asarray(scan_world_pts, dtype=float).reshape(-1, 2))
    elif scan is not None:
        world = scan_to_world_points(pose, scan)
        if world.size:
            chunks.append(world)
    if local_view is not None:
        costs = np.asarray(local_view.costs)
        res = float(local_view.occ.resolution)
        r0, c0 = local_view.world_to_cell(pose.x - radius_m, pose.y - radius_m)
        r1, c1 = local_view.world_to_cell(pose.x + radius_m, pose.y + radius_m)
        h, w = costs.shape
        r0, r1 = max(0, r0), min(h, r1 + 1)
        c0, c1 = max(0, c0), min(w, c1 + 1)
        if r1 > r0 and c1 > c0:
            # Observed-occupied only: unknown (255) speckle on open floor is
            # not inflated by the planner, so routes pass beside it and a
            # guard that treated it as solid stalled there. Real unmapped
            # obstacles come via scan.
            lethal = costs[r0:r1, c0:c1] == LETHAL
            raw = getattr(local_view.occ, "grid", None)
            if raw is not None and np.shape(raw) == costs.shape:
                lethal &= np.asarray(raw)[r0:r1, c0:c1] <= 0
            ys, xs = np.nonzero(lethal)
            if ys.size:
                wx = local_view.origin_x + (xs + c0 + 0.5) * res
                wy = local_view.origin_y + (ys + r0 + 0.5) * res
                chunks.append(np.stack([wx, wy], axis=1))
    if not chunks:
        return np.empty((0, 2))
    pts = np.concatenate(chunks, axis=0)
    d2 = (pts[:, 0] - pose.x) ** 2 + (pts[:, 1] - pose.y) ** 2
    return pts[d2 <= radius_m * radius_m]


def _arc_poses(
    pose: Pose2D, v: float, w: float, dist_m: float, step_m: float
) -> np.ndarray:
    n = max(1, int(math.ceil(dist_m / step_m)))
    s = np.arange(1, n + 1) * (dist_m / n) * (1.0 if v >= 0 else -1.0)
    kappa = w / v if abs(v) > 1e-9 else 0.0
    th0 = pose.theta
    if abs(kappa) < 1e-6:
        xs = pose.x + s * math.cos(th0)
        ys = pose.y + s * math.sin(th0)
        ths = np.full_like(s, th0)
    else:
        ths = th0 + kappa * s
        xs = pose.x + (np.sin(ths) - math.sin(th0)) / kappa
        ys = pose.y - (np.cos(ths) - math.cos(th0)) / kappa
    return np.stack([xs, ys, ths], axis=1)


def _twist_poses(
    pose: Pose2D, vx: float, vy: float, w: float, dist_m: float, step_m: float
) -> np.ndarray:
    """Poses along a constant body twist, every ``step_m`` of travel.

    The general form of ``_arc_poses`` for a base that also moves sideways:
    ``(vx, vy)`` is the velocity in the body frame (+x forward, +y left) and
    ``w`` the turn rate, for ``dist_m`` of travel.
    """
    speed = math.hypot(vx, vy)
    n = max(1, int(math.ceil(dist_m / step_m)))
    if speed < 1e-9:
        return np.repeat(np.array([[pose.x, pose.y, pose.theta]]), n, axis=0)
    t = np.arange(1, n + 1) * (dist_m / n) / speed
    th0 = pose.theta
    if abs(w) < 1e-9:
        c, s = math.cos(th0), math.sin(th0)
        xs = pose.x + (vx * c - vy * s) * t
        ys = pose.y + (vx * s + vy * c) * t
        ths = np.full_like(t, th0)
    else:
        ths = th0 + w * t
        ds, dc = np.sin(ths) - math.sin(th0), np.cos(ths) - math.cos(th0)
        xs = pose.x + (vx * ds + vy * dc) / w
        ys = pose.y + (-vx * dc + vy * ds) / w
    return np.stack([xs, ys, ths], axis=1)


def _rot_poses(pose: Pose2D, sign: float, angle: float, step: float) -> np.ndarray:
    n = max(1, int(math.ceil(angle / step)))
    ths = pose.theta + sign * np.arange(1, n + 1) * (angle / n)
    return np.stack([np.full(n, pose.x), np.full(n, pose.y), ths], axis=1)


def _inside(poses: np.ndarray, pts: np.ndarray, hl: float, hw: float) -> np.ndarray:
    """(K, N) bool: point n inside the rectangle at pose k."""
    dx = pts[None, :, 0] - poses[:, 0:1]
    dy = pts[None, :, 1] - poses[:, 1:2]
    c = np.cos(poses[:, 2:3])
    s = np.sin(poses[:, 2:3])
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    return (np.abs(bx) <= hl) & (np.abs(by) <= hw)


def _rect_dist(poses: np.ndarray, pts: np.ndarray, hl: float, hw: float) -> np.ndarray:
    """(K, N) distance from the rectangle at pose k to point n (0 inside)."""
    dx = pts[None, :, 0] - poses[:, 0:1]
    dy = pts[None, :, 1] - poses[:, 1:2]
    c = np.cos(poses[:, 2:3])
    s = np.sin(poses[:, 2:3])
    ex = np.maximum(np.abs(c * dx + s * dy) - hl, 0.0)
    ey = np.maximum(np.abs(-s * dx + c * dy) - hw, 0.0)
    return np.hypot(ex, ey)


def _to_body(poses: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(K, N) body-frame x and y of point n with the robot at pose k."""
    dx = pts[None, :, 0] - poses[:, 0:1]
    dy = pts[None, :, 1] - poses[:, 1:2]
    c = np.cos(poses[:, 2:3])
    s = np.sin(poses[:, 2:3])
    return c * dx + s * dy, -s * dx + c * dy


def _parts_inside(
    bx: np.ndarray, by: np.ndarray, parts: np.ndarray, pad: float
) -> np.ndarray:
    """Inside any part (rows ``x0, x1, y0, y1`` in the body frame), grown by ``pad``."""
    hit = np.zeros(bx.shape, dtype=bool)
    for x0, x1, y0, y1 in parts:
        hit |= (bx >= x0 - pad) & (bx <= x1 + pad) & (by >= y0 - pad) & (by <= y1 + pad)
    return hit


def _parts_signed_dist(bx: np.ndarray, by: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Signed distance to the nearest part: negative inside, by how deep."""
    out = np.full(bx.shape, np.inf)
    for x0, x1, y0, y1 in parts:
        qx = np.abs(bx - (x0 + x1) / 2.0) - (x1 - x0) / 2.0
        qy = np.abs(by - (y0 + y1) / 2.0) - (y1 - y0) / 2.0
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        out = np.minimum(out, outside + inside)
    return out


def _floor(dist: np.ndarray, cfg: "GuardConfig") -> np.ndarray:
    """How close a motion may bring the body to points it is already near."""
    floor = np.maximum(cfg.min_gap_m, dist - cfg.near_slack_m)
    # A point already closer than ``min_gap_m`` (parked against a table
    # leg, or lidar noise on one 2 cm away) used to fail that floor at the
    # current pose, which blocked every motion, including straight away
    # from it. Such a point may not be approached, but it may be left.
    floor = np.minimum(floor, np.maximum(0.0, dist - TOUCHING_SLACK_M))
    # Inside a part already (signed distance below 0): no deeper.
    return np.where(dist < 0.0, dist - TOUCHING_SLACK_M, floor)


# A part this close to inside the base adds nothing to it.
_PART_TOLERANCE_M = 0.01


class FootprintGuard:
    def __init__(self, cfg: GuardConfig, body=None):
        self.cfg = cfg
        self._hl = cfg.length_m / 2.0
        self._hw = cfg.width_m / 2.0
        # Parts of the body past the base (``robot_body``): anything with
        # ``version`` and ``parts()``; rows ``x0, x1, y0, y1`` in the body frame.
        self._body = body
        self._body_version: Optional[int] = None
        self._parts = np.empty((0, 4))
        # Multi-point maneuver for a turn that is blocked where the body
        # stands (see ``maneuver``). Only the follower's own call (``plan``)
        # starts, advances or cancels it; veto calls leave it alone.
        self.maneuver = ManeuverRunner()

    # --- the body -----------------------------------------------------
    def _refresh_parts(self) -> np.ndarray:
        body = self._body
        if body is None:
            return self._parts
        try:
            version = body.version
            if version == self._body_version:
                return self._parts
            parts = body.parts()
        except Exception:  # noqa: BLE001 - keep the last parts
            return self._parts
        hl, hw, tol = self._hl, self._hw, _PART_TOLERANCE_M
        rows = [
            (p.x_min, p.x_max, p.y_min, p.y_max)
            for p in parts
            if not (
                p.x_min >= -hl - tol
                and p.x_max <= hl + tol
                and p.y_min >= -hw - tol
                and p.y_max <= hw + tol
            )
        ]
        self._parts = np.array(rows, dtype=float).reshape(-1, 4)
        self._body_version = version
        return self._parts

    @property
    def parts(self) -> np.ndarray:
        """Rows ``x0, x1, y0, y1`` (body frame) of what reaches past the base."""
        return self._refresh_parts()

    @property
    def front_m(self) -> float:
        """How far the body reaches ahead of the base origin."""
        parts = self._refresh_parts()
        return max([self._hl] + [float(x1) for _, x1, _, _ in parts])

    @property
    def rear_m(self) -> float:
        """How far the body reaches behind the base origin."""
        parts = self._refresh_parts()
        return max([self._hl] + [-float(x0) for x0, _, _, _ in parts])

    @property
    def half_width_m(self) -> float:
        """How far the body reaches to either side of the base origin."""
        parts = self._refresh_parts()
        return max(
            [self._hw] + [max(abs(float(y0)), abs(float(y1))) for _, _, y0, y1 in parts]
        )

    @property
    def reach_m(self) -> float:
        """The farthest corner of the body from the base origin (a turn's sweep)."""
        parts = self._refresh_parts()
        corners = [math.hypot(self._hl, self._hw)]
        for x0, x1, y0, y1 in parts:
            corners.append(math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1))))
        return max(corners)

    # --- primitives ---------------------------------------------------
    def _split(self, pose: Pose2D, pts: np.ndarray, padding: Optional[float] = None):
        """Split into (far, near, floor) relative to the current pose.

        Points inside the base itself are dropped (footprint clearing:
        self-returns from the chassis/mast, or a stale mark we already
        occupy — a real obstacle there would already be a collision).
        Points between the body and the padding may be passed alongside or
        moved away from, but not approached: each keeps a floor of its current
        distance minus ``near_slack_m`` (never below ``min_gap_m``). A path
        planned without an unmapped table leg otherwise converges onto it and
        the 2 cm margin is eaten by scan latency and track slip.

        ``floor`` has two columns, one for the base and one for the parts; NaN
        where the point is not near that one, so it is checked as a far point.
        """
        p = self.cfg.padding_m if padding is None else padding
        if pts.size == 0:
            return pts, pts, np.empty((0, 2))
        parts = self._refresh_parts()
        here = np.array([[pose.x, pose.y, pose.theta]])
        body = _inside(here, pts, self._hl, self._hw)[0]
        pts = pts[~body]
        near_base = _inside(here, pts, self._hl + p, self._hw + p)[0]
        near_part = np.zeros_like(near_base)
        if len(parts):
            bx, by = _to_body(here, pts)
            near_part = _parts_inside(bx, by, parts, p)[0]
        near = near_base | near_part
        near_pts = pts[near]
        floor = np.full((len(near_pts), 2), np.nan)
        nb = near_base[near]
        if nb.any():
            dist = _rect_dist(here, near_pts[nb], self._hl, self._hw)[0]
            floor[nb, 0] = _floor(dist, self.cfg)
        npart = near_part[near]
        if npart.any():
            bx, by = _to_body(here, near_pts[npart])
            floor[npart, 1] = _floor(_parts_signed_dist(bx, by, parts)[0], self.cfg)
        return pts[~near], near_pts, floor

    def _hits(
        self,
        poses: np.ndarray,
        far: np.ndarray,
        near: np.ndarray,
        floor: np.ndarray,
        padding: Optional[float] = None,
    ) -> np.ndarray:
        hit = np.zeros(len(poses), dtype=bool)
        p = self.cfg.padding_m if padding is None else padding
        parts = self._refresh_parts()
        if far.size:
            hit |= _inside(poses, far, self._hl + p, self._hw + p).any(axis=1)
            if len(parts):
                bx, by = _to_body(poses, far)
                hit |= _parts_inside(bx, by, parts, p).any(axis=1)
        if near.size:
            floor = np.asarray(floor, dtype=float).reshape(len(near), -1)
            fb = floor[:, 0]
            by_floor = ~np.isnan(fb)
            if by_floor.any():
                d = _rect_dist(poses, near[by_floor], self._hl, self._hw)
                hit |= (d < fb[by_floor][None, :]).any(axis=1)
            if (~by_floor).any():
                hit |= _inside(poses, near[~by_floor], self._hl + p, self._hw + p).any(
                    axis=1
                )
            if len(parts) and floor.shape[1] > 1:
                fp = floor[:, 1]
                part_floor = ~np.isnan(fp)
                bx, by = _to_body(poses, near)
                if part_floor.any():
                    d = _parts_signed_dist(bx[:, part_floor], by[:, part_floor], parts)
                    hit |= (d < fp[part_floor][None, :]).any(axis=1)
                if (~part_floor).any():
                    hit |= _parts_inside(
                        bx[:, ~part_floor], by[:, ~part_floor], parts, p
                    ).any(axis=1)
        return hit

    def _first_hit(
        self, poses: np.ndarray, far: np.ndarray, near: np.ndarray, floor: np.ndarray
    ) -> int:
        """Index of the first colliding pose, or len(poses)."""
        idx = np.flatnonzero(self._hits(poses, far, near, floor))
        return int(idx[0]) if idx.size else len(poses)

    def free_distance(
        self,
        pose: Pose2D,
        v: float,
        w: float,
        pts: np.ndarray,
        horizon_m: float,
        vy: float = 0.0,
    ) -> float:
        """Free travel along the twist ``(v, vy, w)`` before the body hits something."""
        far, near, floor = self._split(pose, pts)
        if abs(vy) > 1e-9:
            poses = _twist_poses(pose, v, vy, w, horizon_m, self.cfg.step_m)
        else:
            poses = _arc_poses(pose, v, w, horizon_m, self.cfg.step_m)
        k = self._first_hit(poses, far, near, floor)
        if k >= len(poses):
            return math.inf
        return k * (horizon_m / len(poses))

    def _free_distances_batch(
        self,
        pose: Pose2D,
        v: float,
        kappas: np.ndarray,
        pts: np.ndarray,
        horizon_m: float,
    ) -> np.ndarray:
        """Free arc length for many curvatures in one vectorised pass.

        Must sample at ``cfg.step_m`` like :meth:`free_distance`: the veto
        re-checks the chosen arc with it, and a coarser step here picks arcs
        the veto then zeroes (a dead stop beside the obstacle).
        """
        step_m = self.cfg.step_m
        out = np.full(len(kappas), math.inf)
        far, near, floor = self._split(pose, pts)
        reach = horizon_m + self.reach_m + self.cfg.padding_m
        if far.size:
            d2 = (far[:, 0] - pose.x) ** 2 + (far[:, 1] - pose.y) ** 2
            far = far[d2 <= reach * reach]
        if far.size == 0 and near.size == 0:
            return out
        poses = np.concatenate(
            [_arc_poses(pose, v, v * float(k), horizon_m, step_m) for k in kappas]
        )
        k = len(poses) // len(kappas)
        hit = self._hits(poses, far, near, floor).reshape(len(kappas), k)
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        out[any_hit] = first[any_hit] * (horizon_m / k)
        return out

    def free_rotation(self, pose: Pose2D, sign: float, pts: np.ndarray) -> float:
        p = min(self.cfg.rot_padding_m, self.cfg.padding_m)
        far, near, floor = self._split(pose, pts, p)
        ang = self.cfg.rot_horizon_rad
        poses = _rot_poses(pose, sign, ang, self.cfg.rot_step_rad)
        idx = np.flatnonzero(self._hits(poses, far, near, floor, p))
        if idx.size == 0:
            return math.inf
        return int(idx[0]) * (ang / len(poses))

    def clearance(self, pose: Pose2D, pts: np.ndarray) -> float:
        """Distance from the (unpadded) body to the nearest point."""
        return self.nearest(pose, pts)[0]

    def nearest(self, pose: Pose2D, pts: np.ndarray) -> Tuple[float, float, float]:
        """(distance from the body, body-frame x, y) of the nearest point."""
        if pts.size == 0:
            return math.inf, math.nan, math.nan
        dx = pts[:, 0] - pose.x
        dy = pts[:, 1] - pose.y
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        fx = c * dx + s * dy
        fy = -s * dx + c * dy
        bx = np.abs(fx) - self._hl
        by = np.abs(fy) - self._hw
        d = np.hypot(np.maximum(bx, 0.0), np.maximum(by, 0.0))
        parts = self._refresh_parts()
        if len(parts):
            sd = _parts_signed_dist(fx[None, :], fy[None, :], parts)[0]
            d = np.minimum(d, np.maximum(sd, 0.0))
        i = int(np.argmin(d))
        return float(d[i]), float(fx[i]), float(fy[i])

    # --- policy -------------------------------------------------------
    def _regulate(self, v: float, free_m: float) -> float:
        cfg = self.cfg
        if not math.isfinite(free_m):
            return abs(v)
        return max(
            0.0, min(abs(v), (free_m - cfg.stop_gap_m) / cfg.time_to_collision_s)
        )

    def _drivable(self, v: float, w: float) -> Tuple[float, float]:
        """Keep an arc that the base sanitizer will not turn into a spin."""
        return keep_arc_inside_envelope(
            v,
            w,
            spin_vx_floor=self.cfg.base_spin_vx_floor,
            min_turn_radius_m=self.cfg.min_turn_radius_m,
        )

    def guard(
        self,
        pose: Pose2D,
        vx: float,
        vtheta: float,
        pts: np.ndarray,
        *,
        target: Optional[Pose2D] = None,
        max_dist_m: Optional[float] = None,
        prefer_sign: float = 0.0,
        allow_steer: bool = True,
        plan: bool = False,
        maneuver_ok: bool = True,
        goal_pose: Optional[Pose2D] = None,
        vy: float = 0.0,
    ) -> GuardResult:
        """Shape one command so the rectangle does not hit anything.

        ``vy`` is the sideways speed of a base that slides (+ left). A slide
        is regulated along its own line and never steered: with no room it
        stops, and the caller decides what to do instead.

        ``plan`` marks the follower's own call for this tick. Only that call
        may run a multi-point maneuver when a turn is blocked; the final
        gate's veto calls (``plan=False``) only check a command.
        ``maneuver_ok=False`` says something else owns the turn this tick
        (the blocked-path logic is steering round an obstacle): no maneuver
        is started and a running one is dropped.
        ``goal_pose`` (car-like base near its goal) asks for a parking
        maneuver to that pose, even inside the xy tolerance.
        """
        cfg = self.cfg
        if plan:
            self.maneuver.tick()
            if not maneuver_ok:
                self.maneuver.cancel()
        horizon = cfg.horizon_m
        if max_dist_m is not None:
            horizon = max(0.1, min(horizon, float(max_dist_m) + cfg.stop_gap_m + 0.05))
        if abs(vy) >= 1e-3:
            if plan:
                # The follower slides on: any maneuver has done its job.
                self.maneuver.cancel()
            return self._guard_slide(pose, vx, vy, vtheta, pts, horizon)
        if abs(vx) < 1e-3:
            if abs(vtheta) < 1e-3:
                if plan:
                    # The follower wants nothing (at the goal): a half-run
                    # maneuver must not resume later from a stale start.
                    self.maneuver.cancel()
                return GuardResult(0.0, 0.0, "clear", math.inf, False)
            if plan and self.maneuver.active:
                # Mid-maneuver: finish it. It may be turning the other way
                # or translating to make the room this turn needs.
                move = self.maneuver.step(self, pose, pts)
                if move is not None:
                    return GuardResult(
                        move[0], move[2], "maneuver", math.inf, False, vy=move[1]
                    )
            if plan and maneuver_ok and self.maneuver.holding:
                # A plan was just abandoned. Stand still for a moment, then
                # plan again from where the robot now is.
                return GuardResult(0.0, 0.0, "maneuver", math.inf, False)
            if cfg.min_turn_radius_m is not None:
                # A car cannot turn where it stands: every turn is a maneuver.
                if plan and maneuver_ok and (allow_steer or goal_pose is not None):
                    move = self.maneuver.start(
                        self, pose, pts, target, goal_pose=goal_pose
                    )
                    if move is not None:
                        return GuardResult(
                            move[0], move[2], "maneuver", math.inf, False, vy=move[1]
                        )
                if allow_steer:
                    alt = self.best_forward_arc(pose, pts, target, horizon, prefer_sign)
                    if alt is not None:
                        return GuardResult(alt[0], alt[1], "steer", alt[2], True)
                return GuardResult(0.0, 0.0, "blocked", 0.0, True)
            free = self.free_rotation(pose, math.copysign(1.0, vtheta), pts)
            if free >= min(cfg.rot_horizon_rad, abs(vtheta) * 0.5 + cfg.rot_step_rad):
                if plan and self.maneuver.searching:
                    # Whatever blocked the turn has gone: no maneuver needed.
                    self.maneuver.cancel()
                return GuardResult(0.0, vtheta, "clear", math.inf, False)
            if allow_steer:
                if plan and maneuver_ok:
                    # The turn does not fit here. Search for a short sequence
                    # of moves (other way, back up, ...) that ends facing the
                    # route with room to drive.
                    move = self.maneuver.start(self, pose, pts, target)
                    if move is not None:
                        return GuardResult(
                            move[0], move[2], "maneuver", math.inf, False, vy=move[1]
                        )
                # No maneuver within reach: creep along a free forward arc
                # in case the room to turn is further on.
                alt = self.best_forward_arc(pose, pts, target, horizon, prefer_sign)
                if alt is not None:
                    return GuardResult(alt[0], alt[1], "steer", alt[2], True)
            return GuardResult(0.0, 0.0, "blocked", 0.0, True)

        if plan:
            # The follower is translating again (driving on, or its short
            # reverse at the goal): any maneuver has done its job.
            self.maneuver.cancel()
        free = self.free_distance(pose, vx, vtheta, pts, horizon)
        v_ok = self._regulate(vx, free)
        need = cfg.alt_min_free_m if allow_steer else cfg.stop_gap_m + 0.02
        if allow_steer and vx > 0.0 and math.isfinite(free) and free < horizon:
            # Collision somewhere on the nominal arc: steer early if a clearly
            # freer forward arc exists, instead of closing to the stop gap.
            alt = self.best_forward_arc(
                pose, pts, target, horizon, prefer_sign, speed=abs(vx)
            )
            if alt is not None and alt[2] > free + 0.2:
                return GuardResult(alt[0], alt[1], "steer", alt[2], False)
        if v_ok >= min(abs(vx), BASE_LIN_EPS_MPS) and free >= min(need, horizon):
            scale = v_ok / abs(vx)
            v, w = self._drivable(math.copysign(v_ok, vx), vtheta * scale)
            # A crawl under the base deadband arrives as zero and never ramps.
            if twist_reaches_base(v, w):
                state = "clear" if scale >= 0.999 else "slow"
                return GuardResult(v, w, state, free, False)
        if vx > 0.0 and allow_steer:
            alt = self.best_forward_arc(pose, pts, target, horizon, prefer_sign)
            if alt is not None:
                return GuardResult(alt[0], alt[1], "steer", alt[2], False)
            # No better arc: the nominal one is short but free — crawl it.
            if v_ok >= 0.03:
                scale = v_ok / abs(vx)
                v, w = self._drivable(math.copysign(v_ok, vx), vtheta * scale)
                if twist_reaches_base(v, w):
                    return GuardResult(v, w, "slow", free, False)
            # Nothing forward: rotate toward the target only if the sweep is free.
            if target is not None and cfg.min_turn_radius_m is None:
                bearing = conv.normalize_angle(
                    math.atan2(target.y - pose.y, target.x - pose.x) - pose.theta
                )
                sign = (
                    math.copysign(1.0, bearing)
                    if abs(bearing) > 1e-3
                    else (prefer_sign or 1.0)
                )
                for sg in (sign, -sign):
                    if self.free_rotation(pose, sg, pts) >= cfg.rot_horizon_rad * 0.5:
                        return GuardResult(0.0, sg * 0.4, "rotate", free, False)
        return GuardResult(0.0, 0.0, "blocked", free, True)

    def _guard_slide(
        self,
        pose: Pose2D,
        vx: float,
        vy: float,
        vtheta: float,
        pts: np.ndarray,
        horizon: float,
    ) -> GuardResult:
        """Regulate a sideways or diagonal command by the free travel along it."""
        cfg = self.cfg
        speed = math.hypot(vx, vy)
        free = self.free_distance(pose, vx, vtheta, pts, horizon, vy=vy)
        v_ok = self._regulate(speed, free)
        if v_ok >= min(speed, BASE_LIN_EPS_MPS) and free >= min(
            cfg.stop_gap_m + 0.02, horizon
        ):
            scale = v_ok / speed
            if twist_reaches_base(vx * scale, vtheta * scale, vy * scale):
                state = "clear" if scale >= 0.999 else "slow"
                return GuardResult(
                    vx * scale, vtheta * scale, state, free, False, vy=vy * scale
                )
        return GuardResult(0.0, 0.0, "blocked", free, False)

    def best_forward_arc(
        self,
        pose: Pose2D,
        pts: np.ndarray,
        target: Optional[Pose2D],
        horizon: float,
        prefer_sign: float,
        speed: float = 0.0,
    ) -> Optional[Tuple[float, float, float]]:
        cfg = self.cfg
        v = max(cfg.alt_speed_mps, min(float(speed), 0.25))
        kmax = cfg.alt_max_curvature
        if cfg.min_turn_radius_m is not None:
            kmax = min(kmax, 1.0 / float(cfg.min_turn_radius_m))
        kappas = np.linspace(-kmax, kmax, cfg.alt_samples)
        frees = self._free_distances_batch(pose, v, kappas, pts, horizon)
        best = None
        best_score = math.inf
        for kappa, free in zip(kappas, frees):
            w = v * float(kappa)
            if free < cfg.alt_min_free_m:
                continue
            travel = min(free, horizon, 0.4)
            end = _arc_poses(pose, v, w, travel, travel)[-1]
            if target is not None:
                score = math.hypot(target.x - end[0], target.y - end[1])
                score += 0.3 * abs(
                    conv.normalize_angle(
                        math.atan2(target.y - end[1], target.x - end[0]) - end[2]
                    )
                )
            else:
                score = abs(float(kappa))
            score -= 0.3 * min(free, horizon)
            if prefer_sign and kappa * prefer_sign < 0:
                score += 0.15
            if score < best_score:
                v_ok = max(0.05, min(v, self._regulate(v, free)))
                v_cmd, w_cmd = self._drivable(v_ok, w * v_ok / v)
                # |w| under the base deadband is deleted, so this arc is
                # driven straight. Do not offer it as a way around a bumper.
                if (
                    cfg.min_turn_radius_m is None
                    and 0.0 < abs(w_cmd) < BASE_ANG_EPS_RAD_S
                ):
                    continue
                best_score = score
                best = (v_cmd, w_cmd, free)
        return best
