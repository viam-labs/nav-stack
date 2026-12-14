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
mapping came out at 2-4 cm and localizing at 2-3.5 cm on the runs that had
failed. A 15 degree ramp needs the robot's tilt (``tilt``): 11 cm without,
0.8 cm with the IMU's roll and pitch.

A 2D lidar is the one-layer case (``flat=True``): each cell keeps a wall
segment, a line fitted to its points in the floor plane.

:class:`OdometryFromLidar` wraps SLAM's sensors so the engine's odometry is
this pose chain; the engine itself is unchanged. For a 3D lidar it always
is. For a 2D lidar it is only while the wheels slip (unless asked for all
the time): one layer of points gives a noisier chain than good wheels do
(LILocBench: 2.5-4.5 cm over a second against the wheels' 1.1-1.5), and
SLAM localized 0.5-2 cm worse following it there. So the lidar odometry
watches the wheels and takes over when the two disagree the way slipping
wheels do; on the same dataset's 2D lidar the wheel-slip run then maps at
2.3 cm where it ended 6.4 m off, and the office recordings are untouched.
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Optional, Tuple

import numpy as np

from ..config import BASE_VELOCITY_Y_FORWARD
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

    def carry(self, motion: np.ndarray) -> None:
        """Move the chain by ``motion`` (body axes) without a frame: one that is not to be trusted."""
        self.pose = _compose(self.pose, np.asarray(motion, dtype=float))
        self.pose[2] = conv.normalize_angle(float(self.pose[2]))
        self._last_motion = np.asarray(motion, dtype=float).copy()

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
    return conv.level_points(points, roll, pitch)


# Fewer points than this in a frame and it is not registered.
_MIN_FRAME_POINTS = 200
_MIN_FLAT_POINTS = 30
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
# A 2D lidar on a slope sees the floor ahead and walls at other heights (on
# IILABS 3D's ramp its odometry was 7.5 cm a second off where the wheels were
# 1.9): past this lean its scans are not registered and the robot's own
# odometry carries the chain.
_FLAT_MAX_LEAN_RAD = math.radians(2.0)

# -- a 2D lidar under ``auto``: the wheels lead, the lidar watches them -----
# On a robot with good wheels a 2D lidar's odometry is the noisier of the two
# (LILocBench, over one second: 2.5-4.5 cm against the wheels' 1.1-1.5 cm),
# and SLAM localized 0.5-2 cm worse following it. So SLAM keeps the robot's
# own odometry, untouched, and the lidar odometry runs beside it at this
# period, looking for slip.
_WATCH_PERIOD_S = 0.2
# Slip is the two disagreeing steadily and by a large share of what the wheels
# report: leaky sums of the disagreement (lidar motion less own motion, frame
# by frame) against leaky sums of the own motion's size.
#   Heading, over ``_SLIP_TURN_TAU_S``: more than ``_SLIP_TURN_RAD`` and more
#     than ``_SLIP_SHARE`` of the turning the wheels report. On IILABS 3D's
#     wheel-slip run the wheels report 2 to 6 degrees a second of turning that
#     does not happen, 240 degrees in 40 s.
#   Travel, over ``_SLIP_TRAVEL_TAU_S``: more than ``_SLIP_TRAVEL_M`` and more
#     than ``_SLIP_SHARE`` of the distance the wheels report: wheels spinning
#     against something, or on a slick floor.
# Across 22 recordings (LILocBench, OpenLORIS office, IILABS 3D's Hokuyo;
# 2026-12-12) the heading rule holds on 87% of the wheel-slip run, on 0.1% of
# one other mecanum run and on no office run; the travel rule on none but
# 0.1% of the elevator ride. A lidar that lags the wheels by 0.1 s disagrees
# with them by a few cm and degrees whenever the robot speeds up or turns,
# but by a small share of the motion, and it passes.
_SLIP_TURN_TAU_S = 3.0
_SLIP_TURN_RAD = math.radians(4.0)
_SLIP_TRAVEL_TAU_S = 1.0
_SLIP_TRAVEL_M = 0.08
_SLIP_SHARE = 0.5
# Slip is wheels doing something the robot does not: it is only looked for
# while the wheels report motion (these sums of it, a slow crawl), so a door
# closing or people passing a parked robot cannot read as slip.
_SLIP_MOVING_M = 0.03
_SLIP_MOVING_RAD = math.radians(2.0)
# One frame adds no more disagreement than the motion the wheels report in it
# (or these rates, for a robot that turns or slides while its wheels report
# less): a single wild registration, 12 cm in one frame on a ramp, then counts
# for one frame's worth and passes.
_SLIP_FLOOR_M_S = 0.05
_SLIP_FLOOR_RAD_S = math.radians(2.0)
# The rule must hold on this many frames in a row (one bad registration is
# not slip). Slip is over once both sums have stayed under half their marks
# for ``_SLIP_CALM_S``.
_SLIP_FRAMES = 2
_SLIP_CALM_S = 2.0


def _pose_array(pose: conv.Pose2D) -> np.ndarray:
    return np.array([pose.x, pose.y, pose.theta], dtype=float)


class OdometryFromLidar:
    """SLAM's sensors, with the odometry they report replaced by lidar odometry.

    The engine reads a scan, then the odometry, on every turn of its loop.
    Each new scan is registered (:class:`PlaneOdometry`) from the motion the
    robot's own odometry reports since the last one; the odometry handed on
    is the registered pose with the robot's own motion since that scan added,
    so between frames, and whenever there is no frame to register, the
    robot's odometry carries on from the last registered pose. The twist is
    the robot's own. Everything else is the wrapped sensors'.

    ``mode``: under ``on`` every lidar is registered. Under ``auto`` a 3D lidar
    is, and a 2D lidar only watches: the robot's own odometry is handed on
    untouched until it and the lidar disagree the way slipping wheels do, the
    lidar's motion is handed on while that lasts, and the robot's own motion
    again after it (from where the lidar left the pose, so nothing jumps). A
    robot whose odometry reports no pose (velocities only) is not watched.

    ``y_forward``: the robot's velocities have Y forward and X right (Viam's
    convention) rather than X forward and Y left.
    """

    def __init__(
        self,
        inner,
        *,
        mode: str,
        z_min: float,
        z_max: float,
        y_forward: bool = False,
        log=None,
    ):
        self._inner = inner
        self._mode = str(mode)
        self._z = (float(z_min), float(z_max))
        self._y_forward = bool(y_forward)
        self._log = log
        self._odometry: Optional[PlaneOdometry] = None
        self._last_scan = None
        self._pending = None
        # The robot's own odometry as a pose chain, and where it stood at
        # the last registered frame.
        self._own = np.zeros(3)
        self._own_at: Optional[float] = None
        self._own_at_frame: Optional[np.ndarray] = None
        self._frame_at: Optional[float] = None
        self._last_yaw_integrated: Optional[float] = None
        # A heading sensor leads the chain's yaw from the first reading that has one.
        self._heading_led = False
        self._last_heading: Optional[float] = None
        self._last_pose: Optional[np.ndarray] = None
        self._level: Optional[np.ndarray] = None
        self._level_at = 0.0
        self._active = False
        # Watching for slip (a 2D lidar under ``auto``).
        self._watch = False
        self._slip = False
        self._slips = 0
        self._hot = 0
        self._calm_at: Optional[float] = None
        self._turn_off = 0.0
        self._turn_own = 0.0
        self._travel_off = np.zeros(2)
        self._travel_own = 0.0
        # The pose handed on at the last frame, once slip has been seen;
        # until then the robot's own odometry goes through untouched.
        self._out_at_frame: Optional[np.ndarray] = None
        # Set when registering a frame raised: no frame is registered after it.
        self._error: Optional[str] = None
        # Whether the robot's odometry has handed on a reading yet.
        self._raw_seen = False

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
        if raw is None and self._raw_seen:
            # No new reading since the last turn: nothing is handed on, as the
            # robot's own sensors would hand on nothing. A new frame waits for
            # the next reading, so it is registered with the robot's motion as
            # its guess, and SLAM judges the step against the time between
            # real readings. A reading made up here carried the last reading's
            # time and no turn rate, so SLAM refused a turn made since then as
            # a jump (G2-Genie, 2026-12-14: 12-15 deg, turning in place).
            return None
        self._raw_seen = self._raw_seen or raw is not None
        self._follow_own(raw)
        scan, self._pending = self._pending, None
        if scan is not None and self._error is None:
            held = None if self._odometry is None else self._odometry.pose.copy()
            try:
                self._register(scan, raw)
            except Exception as exc:  # noqa: BLE001 - SLAM must keep its odometry
                self._stop_after(exc, held)
        if self._odometry is None:
            return raw
        if self._watch:
            base = self._out_at_frame
        else:
            base = self._odometry.pose if self._active else None
        if base is None:
            return raw
        since = _compose(_inverse(self._own_at_frame), self._own)
        pose = _compose(base, since)
        out = conv.Pose2D(
            float(pose[0]), float(pose[1]), conv.normalize_angle(float(pose[2]))
        )
        if raw is None:
            return conv.OdomReading(0.0, 0.0, 0.0, pose=out)
        # The heading describes the robot's own odometry, which the pose no
        # longer is (the chain's yaw already follows it). The gyro's sum
        # stays: SLAM checks each step against the turn it measured.
        return dataclasses.replace(raw, pose=out, heading_rad=None)

    def status(self) -> dict:
        odo = self._odometry
        return {
            "mode": self._mode,
            "active": bool(self._active),
            "watching": bool(self._watch),
            "slip": bool(self._slip),
            "slips": int(self._slips),
            "error": self._error,
            "frames": 0 if odo is None else odo.frames,
            "held": 0 if odo is None else odo.held,
            "last_matched_points": 0 if odo is None else odo.last_matched,
            "last_ms": 0.0 if odo is None else round(odo.last_ms, 1),
            "planes": 0 if odo is None else odo.planes(),
        }

    def _stop_after(self, exc: Exception, held: Optional[np.ndarray]) -> None:
        """Registering a frame raised: register no more, and let the robot's own odometry carry on.

        The pose handed on stays where the last registered frame left it,
        with the robot's own motion since that frame added, so nothing jumps;
        a failure on the first frame leaves the robot's odometry untouched.
        """
        self._error = f"{type(exc).__name__}: {exc}"
        if self._odometry is not None and held is not None:
            self._odometry.pose = held
        self._slip = False
        if self._log is not None:
            self._log(
                f"lidar odometry: stopped after an error ({self._error}): "
                "SLAM follows the robot's own odometry"
            )

    def _follow_own(self, raw: Optional[conv.OdomReading]) -> None:
        """Advance the robot's own odometry chain by ``raw``, as the engine would read it."""
        now = time.monotonic()
        if raw is None:
            self._own_at = now
            return
        heading = raw.heading_rad
        # A heading sensor's change stands in for the odometry's own turn, as
        # in the engine; a step no body makes is a compass snap and does not.
        turn_by_heading = None
        if heading is not None and self._last_heading is not None:
            step = conv.normalize_angle(float(heading) - self._last_heading)
            if abs(step) <= _MAX_OWN_STEP_RAD:
                turn_by_heading = step
        if heading is not None:
            self._heading_led = True
        if raw.pose is not None:
            pose = _pose_array(raw.pose)
            if not self._heading_led or self._last_pose is None:
                self._own = pose
            else:
                d = _compose(_inverse(self._last_pose), pose)
                if turn_by_heading is not None:
                    d[2] = turn_by_heading
                self._own = _compose(self._own, d)
            self._last_pose = pose
        elif self._own_at is not None:
            dt = min(max(now - self._own_at, 0.0), 0.5)
            turn = float(raw.vtheta) * dt
            if raw.yaw_integrated is not None and self._last_yaw_integrated is not None:
                turn = float(raw.yaw_integrated) - self._last_yaw_integrated
            if turn_by_heading is not None:
                turn = turn_by_heading
            if self._y_forward:
                forward, left = float(raw.vy), -float(raw.vx)
            else:
                forward, left = float(raw.vx), float(raw.vy)
            self._own = _compose(self._own, np.array([forward * dt, left * dt, turn]))
        if raw.yaw_integrated is not None:
            self._last_yaw_integrated = float(raw.yaw_integrated)
        self._last_heading = None if heading is None else float(heading)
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

    def _frame_points(self, scan) -> Tuple[Optional[np.ndarray], bool, bool]:
        """``(points, flat, leveled)`` to register for ``scan``.

        ``leveled``: every cloud was already turned level by the robot's lean
        where the scan was made, so it must not be leveled again here.
        """
        clouds, leveled = [], []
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
                    leveled.append(bool(getattr(frame, "leveled", False)))
        if not clouds:
            xyz = getattr(scan, "cloud_xyz", None)
            if xyz is not None and len(xyz):
                clouds.append(np.asarray(xyz, dtype=float))
                leveled.append(bool(getattr(scan, "leveled", False)))
        # 3D when some lidar sees height. Two 2D lidars at different heights
        # (tracer2a: 0.21 and 1.2 m) are flat each, though their points
        # together span a meter.
        if any(float(np.ptp(c[:, 2])) > _PLANAR_SPAN_M for c in clouds):
            pts = clouds[0] if len(clouds) == 1 else np.vstack(clouds)
            return pts, False, all(leveled)
        return np.asarray(scan.to_points(), dtype=float), True, False

    def _register(self, scan, raw: Optional[conv.OdomReading]) -> None:
        pts, flat, leveled = self._frame_points(scan)
        if pts is None or len(pts) < (_MIN_FLAT_POINTS if flat else _MIN_FRAME_POINTS):
            return
        watch = flat and self._mode != "on"
        if watch and (raw is None or raw.pose is None):
            # Slip is judged against wheels that report where they are.
            return
        now = time.monotonic()
        if self._odometry is None:
            self._odometry = PlaneOdometry(
                z_min=self._z[0], z_max=self._z[1], flat=flat
            )
            # The chain starts where the robot's own odometry stands, so the
            # pose handed on does not jump when it takes over.
            self._odometry.pose = self._own.copy()
            self._own_at_frame = self._own.copy()
            self._watch = watch
            if self._log is not None:
                self._log(
                    "lidar odometry: "
                    + (
                        "watching 2D scans for wheel slip"
                        if watch
                        else "registering "
                        + ("2D scans" if flat else "3D frames")
                        + " for SLAM's motion"
                    )
                )
        elif (
            self._watch
            and not self._slip
            and self._frame_at is not None
            and now - self._frame_at < _WATCH_PERIOD_S - 1e-6
        ):
            return
        own = _compose(_inverse(self._own_at_frame), self._own)
        own[2] = conv.normalize_angle(float(own[2]))
        # A step the robot cannot have made between two frames is its
        # odometry starting over, not motion.
        sane = raw is not None and (
            math.hypot(own[0], own[1]) <= _MAX_OWN_STEP_M
            and abs(own[2]) <= _MAX_OWN_STEP_RAD
        )
        # A cloud leveled where its scan was made is level already.
        lean = None if leveled else self._lean(raw)
        if (
            flat
            and lean is not None
            and math.hypot(lean[0], lean[1]) > _FLAT_MAX_LEAN_RAD
        ):
            self._on_slope(own if sane else None)
        else:
            guess = (
                conv.Pose2D(float(own[0]), float(own[1]), float(own[2]))
                if sane
                else None
            )
            step = self._odometry.step(pts, guess, tilt=lean)
            if self._watch:
                seen = np.array([step.motion.x, step.motion.y, step.motion.theta])
                self._judge(own if sane else None, seen, now)
            else:
                self._active = True
        self._own_at_frame = self._own.copy()
        self._frame_at = now

    def _on_slope(self, own: Optional[np.ndarray]) -> None:
        """A 2D scan taken on a slope: the robot's own motion carries the chain."""
        if own is not None:
            self._odometry.carry(own)
            self._advance_out(own)
        if self._slip:
            self._end_slip("the robot is on a slope")
        self._forget_sums()

    def _advance_out(self, motion: np.ndarray) -> None:
        if self._out_at_frame is not None:
            self._out_at_frame = _compose(self._out_at_frame, motion)
            self._out_at_frame[2] = conv.normalize_angle(float(self._out_at_frame[2]))

    def _forget_sums(self) -> None:
        self._turn_off = self._turn_own = self._travel_own = 0.0
        self._travel_off = np.zeros(2)
        self._hot = 0
        self._calm_at = None

    def _judge(self, own: Optional[np.ndarray], seen: np.ndarray, now: float) -> None:
        """One watched frame: ``own`` and ``seen`` are the motion since the last one by the wheels and by the lidar."""
        was_slipping = self._slip
        if own is None:
            # The robot's odometry started over: nothing to compare, and
            # only the lidar knows what the robot did meanwhile.
            self._forget_sums()
            self._advance_out(seen)
            return
        dt = 0.0 if self._frame_at is None else min(max(now - self._frame_at, 0.0), 1.0)
        fade_turn = math.exp(-dt / _SLIP_TURN_TAU_S)
        fade_travel = math.exp(-dt / _SLIP_TRAVEL_TAU_S)
        own_turn, own_travel = abs(float(own[2])), math.hypot(own[0], own[1])
        most_turn = max(own_turn, _SLIP_FLOOR_RAD_S * dt)
        off_turn = conv.normalize_angle(float(seen[2] - own[2]))
        off_turn = min(max(off_turn, -most_turn), most_turn)
        off_travel = seen[:2] - own[:2]
        size = float(np.hypot(off_travel[0], off_travel[1]))
        most_travel = max(own_travel, _SLIP_FLOOR_M_S * dt)
        if size > most_travel:
            off_travel = off_travel * (most_travel / size)
        self._turn_off = fade_turn * self._turn_off + off_turn
        self._turn_own = fade_turn * self._turn_own + own_turn
        self._travel_off = fade_travel * self._travel_off + off_travel
        self._travel_own = fade_travel * self._travel_own + own_travel
        turn = abs(self._turn_off)
        travel = float(np.hypot(self._travel_off[0], self._travel_off[1]))
        if not self._slip:
            moving = (
                self._travel_own > _SLIP_MOVING_M or self._turn_own > _SLIP_MOVING_RAD
            )
            slipping = moving and (
                (turn > _SLIP_TURN_RAD and turn > _SLIP_SHARE * self._turn_own)
                or (travel > _SLIP_TRAVEL_M and travel > _SLIP_SHARE * self._travel_own)
            )
            self._hot = self._hot + 1 if slipping else 0
            if self._hot >= _SLIP_FRAMES:
                self._begin_slip(turn, travel)
        elif turn < 0.5 * _SLIP_TURN_RAD and travel < 0.5 * _SLIP_TRAVEL_M:
            if self._calm_at is None:
                self._calm_at = now
            elif now - self._calm_at >= _SLIP_CALM_S:
                self._end_slip("the wheels and the lidar agree again")
        else:
            self._calm_at = None
        if self._out_at_frame is None:
            if self._slip:
                # Slip seen for the first time: the pose handed on starts
                # where the robot's own odometry stands, so nothing jumps.
                self._out_at_frame = self._own.copy()
        else:
            self._advance_out(seen if was_slipping else own)

    def _begin_slip(self, turn: float, travel: float) -> None:
        self._slip = True
        self._active = True
        self._slips += 1
        self._hot = 0
        self._calm_at = None
        if self._log is not None:
            self._log(
                "lidar odometry: the wheels and the lidar disagree "
                f"(heading {math.degrees(turn):.1f} deg, travel {100.0 * travel:.0f} cm): "
                "SLAM follows the lidar's motion until they agree again"
            )

    def _end_slip(self, why: str) -> None:
        self._slip = False
        self._active = False
        self._hot = 0
        self._calm_at = None
        if self._log is not None:
            self._log(f"lidar odometry: {why}: SLAM follows the robot's own odometry")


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
    y_forward = (
        getattr(cfg, "base_velocity_convention", "viam") in BASE_VELOCITY_Y_FORWARD
    )
    return OdometryFromLidar(
        sensors, mode=mode, z_min=z_min, z_max=z_max, y_forward=y_forward, log=log
    )
