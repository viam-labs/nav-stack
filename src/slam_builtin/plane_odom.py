"""Lidar odometry for a robot on a floor: each frame matched in 3D against a map of planes.

SLAM's mapping follows the robot's odometry and corrects it against the map
in 5 cm and 2 degree steps. On a robot whose wheels slip (mecanum wheels
driving sideways, a skid) the odometry is the weak part: on IILABS 3D's
recordings (Livox Mid-360, motion-capture ground truth, 2026-12-11) mapping
ended 25 to 35 cm off on two runs and localizing lost the robot on one, and
with loop closure off it drifted 73 cm in six minutes.

Here every lidar frame is registered against a rolling map of small flat
patches and only x, y and yaw are solved for:

- The map is a grid of ``VOXEL_M`` voxels around the robot. A voxel with
  enough points whose spread is flat keeps that plane (mean and normal); a
  voxel full of clutter keeps nothing.
- A frame's points, thinned to one per ``MATCH_CELL_M``, are placed at a
  guess (the motion the robot's own odometry reports since the last frame,
  or the last frame's motion again) and each is compared with the plane of
  the voxel it lands in or of a face neighbor: Gauss-Newton on those
  point-to-plane distances, robust to returns that belong to nothing (a
  person walking by), with a weak pull to the guess so a direction no plane
  fixes (along a bare corridor) follows it.
- Every point is compared at its own height, so nothing is flattened into
  one 2D outline; planes that face up or down (floor, ceiling, table tops)
  say nothing about x, y or yaw and are left out.

On those recordings, with no loop closure and no IMU, the pose stayed
within 1.3-2.4 cm of ground truth (rms) on every run on level floor, with
wheel odometry as the guess or with none; fed to SLAM as its odometry,
mapping came out at 1-3 cm and localizing at 2-3.5 cm on the runs that had
failed. A 15 degree ramp needs the robot's tilt (``tilt``): 11 cm without,
0.8 cm with the IMU's roll and pitch.

A 2D lidar is the one-layer case (``flat=True``): each cell keeps a wall
segment, a line fitted to its points in the floor plane.

:class:`OdometryFromLidar` wraps SLAM's sensors so the engine's odometry is
this pose chain; the engine itself is unchanged.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Optional, Tuple

import numpy as np

from ..geom import conversions as conv

VOXEL_M = 0.4
# Half-size of the map window: a lidar's 25 m range and some slack. The
# window follows the robot in steps of ``RECENTER_M``.
REACH_M = 28.0
RECENTER_M = 4.0
# One point per cell of this size is matched (about 800 a frame from a Livox
# Mid-360 indoors), and one per ``MAP_CELL_M`` goes into the map. Matching
# 540 to 3,400 points gave the same accuracy; 800 costs 0.04 cores at 10 Hz.
MATCH_CELL_M = 0.6
MAP_CELL_M = 0.12
# A 2D lidar has one plane of points, a few hundred a scan: nearly all are used.
MATCH_CELL_FLAT_M = 0.05
MAP_CELL_FLAT_M = 0.03
# A voxel keeps a plane from this many points, spread across it by at most
# ``FLAT_M`` (standard deviation) and along it by clearly more.
MIN_POINTS = 8
FLAT_M = 0.04
# A voxel's sums stop growing here, so its plane follows a wall that moved.
COUNT_CAP = 400
# Robust kernel width and the farthest a point may be from its plane.
SIGMA_M = 0.05
MAX_RESIDUAL_M = 0.30
# Pull toward the guess, in the units of the normal equations (a point on a
# plane adds up to 1): felt only where fewer than a handful of points
# constrain a direction.
PRIOR_XY = 5.0
PRIOR_YAW = 20.0
ITERATIONS = 12
# Fewer matched points than this, or a solution this far from the guess, and
# the guess stands.
MIN_MATCHED = 30
MAX_STEP_M = 0.5
MAX_STEP_RAD = math.radians(20.0)
# A parked robot does not add the same view to the map again and again.
MAP_MOVE_M = 0.02
MAP_TURN_RAD = math.radians(0.5)
# The first frame only builds the map: thinned to ``MAP_CELL_M`` it already
# puts about ten points on each voxel of a wall. More frames placed by the
# guess alone smear the first planes when the robot is already moving.
WARMUP_FRAMES = 1

_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _thin(points: np.ndarray, cell: float) -> np.ndarray:
    """One point per ``cell``-sized cube."""
    k = np.floor(points / cell).astype(np.int64)
    key = (k[:, 0] * 73856093) ^ (k[:, 1] * 19349663) ^ (k[:, 2] * 83492791)
    return points[np.unique(key, return_index=True)[1]]


def _compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array(
        [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]]
    )


def _inverse(a: np.ndarray) -> np.ndarray:
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2]])


def _place(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.column_stack(
        [
            pose[0] + c * points[:, 0] - s * points[:, 1],
            pose[1] + s * points[:, 0] + c * points[:, 1],
            points[:, 2],
        ]
    )


class _PlaneMap:
    """A window of voxels around the robot, each with the plane of its points."""

    def __init__(self, z_min: float, z_max: float, *, flat: bool) -> None:
        self._flat = bool(flat)
        self._z0 = float(z_min)
        self.n = int(round(2.0 * REACH_M / VOXEL_M))
        self.nz = 1 if flat else int(math.ceil((z_max - z_min) / VOXEL_M)) + 1
        self._ix0 = -(self.n // 2)
        self._iy0 = -(self.n // 2)
        size = self.n * self.n * self.nz
        self._cnt = np.zeros(size, np.float64)
        self._sum = np.zeros((size, 3))
        self._sq = np.zeros((size, 6))
        self.mu = np.zeros((size, 3))
        self.nrm = np.zeros((size, 3), np.float32)
        self.ok = np.zeros(size, bool)
        nz, n = self.nz, self.n
        self.neighbors = (0, n * nz, -n * nz, nz, -nz) + (() if flat else (1, -1))

    def planes(self) -> int:
        return int(self.ok.sum())

    def key(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Voxel index of each point, and whether it (and its neighbors) are in the window."""
        ix = np.floor(q[:, 0] / VOXEL_M).astype(np.int64) - self._ix0
        iy = np.floor(q[:, 1] / VOXEL_M).astype(np.int64) - self._iy0
        if self._flat:
            iz = np.zeros(len(q), np.int64)
        else:
            iz = np.floor((q[:, 2] - self._z0) / VOXEL_M).astype(np.int64)
        n = self.n
        inside = (
            (ix >= 1)
            & (ix < n - 1)
            & (iy >= 1)
            & (iy < n - 1)
            & (iz >= 0)
            & (iz < self.nz)
        )
        return (ix * n + iy) * self.nz + iz, inside

    def recenter(self, x: float, y: float) -> None:
        """Move the window so the robot is near its middle; what falls outside is forgotten."""
        n = self.n
        want_x = int(math.floor(x / VOXEL_M)) - n // 2
        want_y = int(math.floor(y / VOXEL_M)) - n // 2
        dx, dy = want_x - self._ix0, want_y - self._iy0
        if max(abs(dx), abs(dy)) * VOXEL_M < RECENTER_M:
            return
        for name in ("_cnt", "_sum", "_sq", "mu", "nrm", "ok"):
            old = getattr(self, name)
            grid = old.reshape((n, n, self.nz) + old.shape[1:])
            moved = np.zeros_like(grid)
            sx = slice(max(0, dx), min(n, n + dx))
            sy = slice(max(0, dy), min(n, n + dy))
            tx = slice(max(0, -dx), min(n, n - dx))
            ty = slice(max(0, -dy), min(n, n - dy))
            if sx.start < sx.stop and sy.start < sy.stop:
                moved[tx, ty] = grid[sx, sy]
            setattr(self, name, moved.reshape(old.shape))
        self._ix0, self._iy0 = want_x, want_y

    def add(self, q: np.ndarray) -> None:
        """Add world points; refit the plane of every voxel they land in."""
        k, inside = self.key(q)
        q, k = q[inside], k[inside]
        if not len(k):
            return
        u, inv = np.unique(k, return_inverse=True)
        self._cnt[u] += np.bincount(inv, minlength=len(u))
        for j in range(3):
            self._sum[u, j] += np.bincount(inv, weights=q[:, j], minlength=len(u))
        for j, (a, b) in enumerate(_PAIRS):
            self._sq[u, j] += np.bincount(
                inv, weights=q[:, a] * q[:, b], minlength=len(u)
            )
        over = u[self._cnt[u] > COUNT_CAP]
        if len(over):
            scale = COUNT_CAP / self._cnt[over]
            self._cnt[over] = COUNT_CAP
            self._sum[over] *= scale[:, None]
            self._sq[over] *= scale[:, None]
        u = u[self._cnt[u] >= MIN_POINTS]
        if not len(u):
            return
        count = self._cnt[u]
        mu = self._sum[u] / count[:, None]
        cov = np.empty((len(u), 3, 3))
        for j, (a, b) in enumerate(_PAIRS):
            cov[:, a, b] = cov[:, b, a] = self._sq[u, j] / count - mu[:, a] * mu[:, b]
        if self._flat:
            # One layer: a wall is a line in the floor plane.
            w, vec = np.linalg.eigh(cov[:, :2, :2])
            normal = np.zeros((len(u), 3))
            normal[:, :2] = vec[:, :, 0]
        else:
            w, vec = np.linalg.eigh(cov)
            normal = vec[:, :, 0]
        thin, wide = w[:, 0], w[:, 1]
        self.mu[u] = mu
        self.nrm[u] = normal
        self.ok[u] = (
            (thin < FLAT_M**2)
            & (wide > 4.0 * np.maximum(thin, 1e-6))
            & (wide > 0.03**2)
        )


@dataclasses.dataclass
class PlaneStep:
    """One frame's result: the robot's motion since the last frame, in that frame's body axes."""

    motion: conv.Pose2D
    matched: int  # points that had a plane to be compared with
    held: bool  # the guess stood (too little to match, or an implausible answer)


class PlaneOdometry:
    """Pose chain from lidar frames; see the module docstring.

    ``z_min``/``z_max`` bound the points' heights (base_link meters);
    ``flat`` is the 2D-lidar case. Not thread safe: one caller.
    """

    def __init__(self, *, z_min: float = -0.2, z_max: float = 2.0, flat: bool = False):
        self._flat = bool(flat)
        self._z = (float(z_min), float(z_max))
        self._map = _PlaneMap(z_min, z_max, flat=flat)
        self.pose = np.zeros(3)
        self._last_motion = np.zeros(3)
        self._map_pose: Optional[np.ndarray] = None
        self.frames = 0
        self.held = 0
        self.last_matched = 0
        self.last_ms = 0.0

    def planes(self) -> int:
        return self._map.planes()

    def set_pose(self, pose: conv.Pose2D) -> None:
        """Where the chain stands, before the first frame."""
        self.pose = np.array([pose.x, pose.y, pose.theta], dtype=float)

    def step(
        self,
        points: np.ndarray,
        guess: Optional[conv.Pose2D] = None,
        *,
        tilt: Optional[Tuple[float, float]] = None,
    ) -> PlaneStep:
        """Register one frame of base_link points ``(N, 3)`` (``(N, 2)`` when flat).

        ``guess`` is the robot's motion since the last frame as its own
        odometry reports it; without one the last frame's motion is used
        again. ``tilt`` is the robot's ``(roll, pitch)`` in radians: the frame
        is leveled by it first.
        """
        began = time.perf_counter()
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[0] == 0:
            pts = np.empty((0, 3))
        elif pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        else:
            pts = pts[:, :3]
        if self._flat:
            pts = pts.copy()
            pts[:, 2] = 0.0
        elif tilt is not None:
            pts = _level(pts, float(tilt[0]), float(tilt[1]))
        motion = (
            self._last_motion
            if guess is None
            else np.array([guess.x, guess.y, guess.theta], dtype=float)
        )
        predicted = _compose(self.pose, motion)
        new, matched = predicted, 0
        if self.frames >= WARMUP_FRAMES and len(pts):
            cell = MATCH_CELL_FLAT_M if self._flat else MATCH_CELL_M
            new, matched = self._register(_thin(pts, cell), predicted)
        held = self.frames >= WARMUP_FRAMES and matched == 0
        self.held += int(held)
        self._map.recenter(float(new[0]), float(new[1]))
        if len(pts) and self._moved_since_map(new):
            cell = MAP_CELL_FLAT_M if self._flat else MAP_CELL_M
            self._map.add(_place(_thin(pts, cell), new))
            self._map_pose = new.copy()
        done = _compose(_inverse(self.pose), new)
        done[2] = conv.normalize_angle(float(done[2]))
        self.pose = new
        self._last_motion = done
        self.frames += 1
        self.last_matched = matched
        self.last_ms = (time.perf_counter() - began) * 1000.0
        return PlaneStep(
            conv.Pose2D(float(done[0]), float(done[1]), float(done[2])), matched, held
        )

    def _moved_since_map(self, pose: np.ndarray) -> bool:
        last = self._map_pose
        if last is None or self.frames < WARMUP_FRAMES + 20:
            return True
        return (
            math.hypot(pose[0] - last[0], pose[1] - last[1]) > MAP_MOVE_M
            or abs(conv.normalize_angle(float(pose[2] - last[2]))) > MAP_TURN_RAD
        )

    def _register(self, pts: np.ndarray, guess: np.ndarray) -> Tuple[np.ndarray, int]:
        m = self._map
        pose = guess.copy()
        prior = np.array([PRIOR_XY, PRIOR_XY, PRIOR_YAW])
        matched = 0
        for _ in range(ITERATIONS):
            q = _place(pts, pose)
            k, inside = m.key(q)
            best_r = np.full(len(pts), np.inf)
            best_n = np.zeros((len(pts), 3), np.float32)
            for off in m.neighbors:
                kk = np.where(inside, k + off, 0)
                normal = m.nrm[kk]
                r = np.einsum("ij,ij->i", q - m.mu[kk], normal)
                take = inside & m.ok[kk] & (np.abs(r) < np.abs(best_r))
                best_r[take], best_n[take] = r[take], normal[take]
            # Planes that face up or down do not constrain x, y or yaw.
            use = (np.abs(best_r) < MAX_RESIDUAL_M) & (
                np.hypot(best_n[:, 0], best_n[:, 1]) > 0.5
            )
            matched = int(use.sum())
            if matched < MIN_MATCHED:
                return guess, 0
            r, n = best_r[use], best_n[use].astype(float)
            lever = -n[:, 0] * (q[use, 1] - pose[1]) + n[:, 1] * (q[use, 0] - pose[0])
            jac = np.column_stack([n[:, 0], n[:, 1], lever])
            w = (SIGMA_M**2 / (SIGMA_M**2 + r * r)) ** 2
            h = jac.T @ (jac * w[:, None]) + np.diag(prior)
            g = jac.T @ (w * r) + prior * (pose - guess)
            step = np.linalg.solve(h, -g)
            pose += step
            if math.hypot(step[0], step[1]) < 2e-4 and abs(step[2]) < 2e-5:
                break
        if (
            math.hypot(pose[0] - guess[0], pose[1] - guess[1]) > MAX_STEP_M
            or abs(pose[2] - guess[2]) > MAX_STEP_RAD
        ):
            return guess, 0
        return pose, matched


def _level(points: np.ndarray, roll: float, pitch: float) -> np.ndarray:
    """Body-frame points turned by the robot's roll then pitch, so up is up."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    y = cr * points[:, 1] - sr * points[:, 2]
    z = sr * points[:, 1] + cr * points[:, 2]
    return np.column_stack([cp * points[:, 0] + sp * z, y, -sp * points[:, 0] + cp * z])


# Fewer points than this in a frame and it is not registered.
_MIN_FRAME_POINTS = 200
# The most the robot's own odometry may report between two frames.
_MAX_OWN_STEP_M = 1.0
_MAX_OWN_STEP_RAD = math.radians(60.0)
# The robot's lean is taken from where its orientation sensor stood on level
# floor, so a sensor bolted on at an angle does not read as a slope: the first
# reading, unless that is already this steep (a start on a ramp), then slowly
# whatever it reads while within ``_TILT_APPLY_RAD`` of level. A lean under
# ``_TILT_APPLY_RAD`` is left alone: on a floor the frame is level enough, and
# an orientation estimate wobbles by a degree when the robot accelerates.
_TILT_START_RAD = math.radians(3.0)
_TILT_APPLY_RAD = math.radians(1.5)
_TILT_LEVEL_TAU_S = 60.0
# A cloud whose heights span less than this is a 2D lidar's.
_PLANAR_SPAN_M = 0.05


def _pose_array(pose: conv.Pose2D) -> np.ndarray:
    return np.array([pose.x, pose.y, pose.theta], dtype=float)


class OdometryFromLidar:
    """SLAM's sensors, with the odometry they report replaced by lidar odometry.

    The engine reads a scan, then the odometry, on every turn of its loop.
    Each new scan from a 3D lidar is registered (:class:`PlaneOdometry`) from
    the motion the robot's own odometry reports since the last one; the
    odometry handed on is the registered pose with the robot's own motion
    since that scan added, so between frames, and whenever there is no frame
    to register, the robot's odometry carries on from the last registered
    pose. The twist is the robot's own. Everything else is the wrapped
    sensors'.

    ``mode``: ``auto`` registers 3D lidars only, ``on`` 2D lidars too.
    """

    def __init__(self, inner, *, mode: str, z_min: float, z_max: float, log=None):
        self._inner = inner
        self._mode = str(mode)
        self._z = (float(z_min), float(z_max))
        self._log = log
        self._odometry: Optional[PlaneOdometry] = None
        self._last_scan = None
        self._pending = None
        # The robot's own odometry as a pose chain, and where it stood at
        # the last registered frame.
        self._own = np.zeros(3)
        self._own_at: Optional[float] = None
        self._own_at_frame: Optional[np.ndarray] = None
        self._last_yaw_integrated: Optional[float] = None
        self._level: Optional[np.ndarray] = None
        self._level_at = 0.0
        self._active = False

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def get_scan(self, *args, **kwargs):
        scan = self._inner.get_scan(*args, **kwargs)
        if scan is not None and scan is not self._last_scan:
            self._last_scan = scan
            self._pending = scan
        return scan

    def get_odom(self) -> Optional[conv.OdomReading]:
        raw = self._inner.get_odom()
        self._follow_own(raw)
        scan, self._pending = self._pending, None
        if scan is not None:
            self._register(scan, raw)
        if not self._active or self._odometry is None:
            return raw
        since = _compose(_inverse(self._own_at_frame), self._own)
        pose = _compose(self._odometry.pose, since)
        out = conv.Pose2D(
            float(pose[0]), float(pose[1]), conv.normalize_angle(float(pose[2]))
        )
        if raw is None:
            return conv.OdomReading(0.0, 0.0, 0.0, pose=out)
        # The heading and gyro sums describe the robot's own odometry, which
        # the pose no longer is.
        return dataclasses.replace(raw, pose=out, heading_rad=None, yaw_integrated=None)

    def status(self) -> dict:
        odo = self._odometry
        return {
            "mode": self._mode,
            "active": bool(self._active),
            "frames": 0 if odo is None else odo.frames,
            "held": 0 if odo is None else odo.held,
            "last_matched_points": 0 if odo is None else odo.last_matched,
            "last_ms": 0.0 if odo is None else round(odo.last_ms, 1),
            "planes": 0 if odo is None else odo.planes(),
        }

    def _follow_own(self, raw: Optional[conv.OdomReading]) -> None:
        """Advance the robot's own odometry chain by ``raw``."""
        now = time.monotonic()
        if raw is None:
            self._own_at = now
            return
        if raw.pose is not None:
            self._own = _pose_array(raw.pose)
        elif self._own_at is not None:
            dt = min(max(now - self._own_at, 0.0), 0.5)
            turn = float(raw.vtheta) * dt
            if raw.yaw_integrated is not None and self._last_yaw_integrated is not None:
                turn = float(raw.yaw_integrated) - self._last_yaw_integrated
            self._own = _compose(
                self._own, np.array([float(raw.vx) * dt, float(raw.vy) * dt, turn])
            )
        if raw.yaw_integrated is not None:
            self._last_yaw_integrated = float(raw.yaw_integrated)
        self._own_at = now

    def _lean(self, raw: Optional[conv.OdomReading]) -> Optional[Tuple[float, float]]:
        """The robot's ``(roll, pitch)`` off level, or ``None`` on a floor or when unknown."""
        roll, pitch = getattr(raw, "roll", None), getattr(raw, "pitch", None)
        if roll is None or pitch is None:
            return None
        now = time.monotonic()
        read = np.array([float(roll), float(pitch)])
        if self._level is None:
            steep = float(np.hypot(read[0], read[1])) >= _TILT_START_RAD
            self._level = np.zeros(2) if steep else read.copy()
            self._level_at = now
        lean = read - self._level
        dt = min(max(now - self._level_at, 0.0), 1.0)
        self._level_at = now
        if float(np.hypot(lean[0], lean[1])) < _TILT_APPLY_RAD:
            self._level += lean * min(1.0, dt / _TILT_LEVEL_TAU_S)
            return None
        return float(lean[0]), float(lean[1])

    def _frame_points(self, scan) -> Tuple[Optional[np.ndarray], bool]:
        """``(points, flat)`` to register for ``scan``, or ``(None, _)`` to leave it."""
        clouds = []
        frames_fn = getattr(self._inner, "mapping_frames", None)
        if callable(frames_fn):
            try:
                frames = frames_fn() or []
            except Exception:  # noqa: BLE001
                frames = []
            for item in frames:
                frame = item[1] if isinstance(item, tuple) else item
                xyz = getattr(frame, "cloud_xyz", None)
                if xyz is not None and len(xyz):
                    clouds.append(np.asarray(xyz, dtype=float))
        if not clouds:
            xyz = getattr(scan, "cloud_xyz", None)
            if xyz is not None and len(xyz):
                clouds.append(np.asarray(xyz, dtype=float))
        if clouds:
            pts = clouds[0] if len(clouds) == 1 else np.vstack(clouds)
            if float(np.ptp(pts[:, 2])) > _PLANAR_SPAN_M:
                return pts, False
        if self._mode != "on":
            return None, True
        return np.asarray(scan.to_points(), dtype=float), True

    def _register(self, scan, raw: Optional[conv.OdomReading]) -> None:
        pts, flat = self._frame_points(scan)
        if pts is None or len(pts) < (30 if flat else _MIN_FRAME_POINTS):
            return
        if self._odometry is None:
            self._odometry = PlaneOdometry(
                z_min=self._z[0], z_max=self._z[1], flat=flat
            )
            # The chain starts where the robot's own odometry stands, so the
            # pose handed on does not jump when it takes over.
            self._odometry.pose = self._own.copy()
            self._own_at_frame = self._own.copy()
            if self._log is not None:
                self._log(
                    "lidar odometry: registering "
                    + ("2D scans" if flat else "3D frames")
                    + " for SLAM's motion"
                )
        guess = None
        if raw is not None:
            d = _compose(_inverse(self._own_at_frame), self._own)
            # A step the robot cannot have made between two frames is its
            # odometry starting over, not motion.
            if (
                math.hypot(d[0], d[1]) <= _MAX_OWN_STEP_M
                and abs(d[2]) <= _MAX_OWN_STEP_RAD
            ):
                guess = conv.Pose2D(float(d[0]), float(d[1]), float(d[2]))
        self._odometry.step(pts, guess, tilt=self._lean(raw))
        self._own_at_frame = self._own.copy()
        self._active = True


def wrap_sensors(sensors, cfg, *, log=None):
    """``sensors`` with lidar odometry in front of them, as ``cfg.plane_odometry`` says."""
    mode = str(getattr(cfg, "plane_odometry", "auto") or "auto").lower()
    if mode == "off":
        return sensors
    lidars = []
    try:
        lidars = list(cfg.slam_lidars())
    except Exception:  # noqa: BLE001
        lidars = []
    z_min = min([float(lidar.z_min) for lidar in lidars] or [-0.2])
    z_max = max([float(lidar.z_max) for lidar in lidars] or [2.0])
    return OdometryFromLidar(sensors, mode=mode, z_min=z_min, z_max=z_max, log=log)
