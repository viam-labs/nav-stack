"""Sync lidar + odom reads for the builtin SLAM engine."""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
import threading
import time
from collections import deque
from dataclasses import replace
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
from viam.utils import struct_to_dict

from ..config import (
    CLOUD_FRAME_CAMERA_OPTICAL,
    LIDAR_SCAN_GET_LASER_SCAN,
    LIDAR_SCAN_POINT_CLOUD,
    LidarConfig,
    SlamConfig,
)
from ..geom import conversions as conv
from ..sensors import lidar_feed
from ..sensors.point_cloud_read import read_point_cloud
from ..shm import imushm, pcshm
from .odom_samples import sample_at as _sample_at
from .scan_coverage import ScanCoverage


def _abandon_future(fut: concurrent.futures.Future) -> None:
    """Cancel a wedged RPC and swallow its result so it is not left unread."""

    def _done(finished: concurrent.futures.Future) -> None:
        try:
            finished.result()
        except Exception:  # noqa: BLE001
            pass

    if fut.done():
        _done(fut)
    else:
        fut.add_done_callback(_done)
        fut.cancel()


def _get_laser_scan_not_implemented(exc: BaseException) -> bool:
    if isinstance(exc, NotImplementedError):
        return True
    msg = str(exc).lower()
    return (
        "not implemented" in msg
        or "does not support get_laser_scan" in msg
        or "docommand not implemented" in msg
        or "did not return get_laser_scan" in msg
    )


def _scan_content_key(scan: conv.LaserScan2D) -> int:
    """Cheap identity for one lidar revolution (dedupe repeated fetches)."""
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    return hash((ranges.size, ranges.tobytes()))


def _shm_error_is_stale(detail: object) -> bool:
    return "frame too old" in str(detail).lower()


class BuiltinSensors:
    """Thread-safe-ish sensor facade used from the SLAM background loop."""

    def __init__(
        self,
        *,
        cfg: SlamConfig,
        cameras: Mapping[str, object],
        movement_sensor,
        heading_sensor,
        shm_lidar,
        loop: asyncio.AbstractEventLoop,
        logger=None,
        skip_get_laser_scan: Optional[set] = None,
        scan_max_age_s: float = 2.0,
        odom_reader=None,
        lean_sensor=None,
        recorder=None,
    ):
        self._cfg = cfg
        # A ``SlamRecorder`` keeping what is read here, or None. Set and
        # cleared while SLAM runs (``record_start`` / ``record_stop``), so
        # each use reads it once.
        self.recorder = recorder
        self._cameras = dict(cameras or {})
        self._movement = movement_sensor
        self._heading = heading_sensor
        # ``lean_sensor``: an IMU whose gravity gives the lean to level by.
        self._lean_sensor = lean_sensor
        self._tilt = None
        self._lean_reads = 0
        self._lean_failures = 0
        self._lean_last: Optional[tuple] = None
        self._shm = shm_lidar
        self._loop = loop
        self._logger = logger
        self._odom_reader = odom_reader
        self._skip_get_laser_scan = (
            skip_get_laser_scan if skip_get_laser_scan is not None else set()
        )
        # Lidars whose driver refused ``extra.crop``: read whole.
        self._crop_refused: set = set()
        # Reads carrying the crop that failed while plain reads worked.
        self._crop_strikes: dict = {}
        self._scan_max_age_s = float(scan_max_age_s)
        self._scan_cache: Optional[conv.LaserScan2D] = None
        self._scan_cache_at = 0.0  # first time this exact scan content was seen
        # Best estimate of when the lidar took it: shm writer stamp, or when
        # the gRPC read that returned it was sent. Later than the real capture
        # by the driver's own buffering, never earlier.
        self._scan_captured_at = float("nan")
        self._read_captured_at: dict[str, float] = {}
        self._scan_cache_key: Optional[int] = None
        self._scan_fetch_at = 0.0
        # True after a fetch returned nothing. The next successful read is a
        # new observation even if the bytes match the pre-gap cloud (drivers
        # often replay the last frame when a camera or lidar comes back).
        self._scan_had_gap = False
        # Lidars whose gRPC read is still in flight. That is not a dropout.
        self._lidar_pending: set[str] = set()
        # Last per-sensor scans, including depth cameras left out of the match.
        self._odom_taken_at: Optional[float] = None
        self._mapping_frames: list = []
        # One gRPC read of every lidar together, in flight between turns:
        # (future, when it was sent, lidar names). One at a time, so a dead
        # camera that ignores cancel does not stack a new GetPointCloud on
        # every tick — that wedges the module loop, so localization stays
        # blind after the device returns.
        self._lidar_read: Optional[
            tuple[concurrent.futures.Future, float, tuple[str, ...]]
        ] = None
        # Point clouds are decoded here, off the module's event loop, which
        # also runs the odometry sampler and Base.SetVelocity.
        self._parse_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="slam-lidar-parse"
        )
        # Each lidar's last scan content, and when the next read may go out
        # after one that brought nothing new (``_poll_lidars_grpc``).
        self._lidar_content: dict[str, int] = {}
        self._next_lidar_read_at = 0.0
        self._heading_debug: dict = {"source": "none", "heading_rad": None}
        # Gyro-integrated yaw fallback from heading_sensor AngularVelocity
        # (wit-motion exposes deg/s); used only when no absolute orientation.
        self._gyro_heading_rad: Optional[float] = None
        self._gyro_heading_t: Optional[float] = None
        # False while async framesystem mount resolve is in flight — avoid
        # painting keyframes with identity mounts before FS applies.
        self._mounts_ready: bool = True
        # Wheel odom is a gRPC round-trip on the shared module loop. Never
        # block the SLAM tick on it: keep one read in flight, collect it when
        # done, and let the reader's zero-order hold bridge the gap. Blocking
        # 1 s + cancel per tick froze the map pose (IMU fallback has vx=0)
        # whenever soft-loc / global_localize owned the loop.
        self._odom_fut: Optional[concurrent.futures.Future] = None
        self._odom_fut_at = 0.0
        self._odom_last_ok_at: Optional[float] = None
        # Why the last odometry read failed (``pose_sensor_status``).
        self._odom_last_error: Optional[str] = None
        # When the background sampler started, and what ``pose_sensor_status``
        # last said, to log each change once.
        self._sampler_started_at: Optional[float] = None
        self._pose_sensor_state = "ok"
        self._pose_sensor_lost_since: Optional[float] = None
        self._pose_sensor_losses = 0
        self._odom_reads = 0
        self._odom_misses = 0  # tick with no fresh wheel sample
        self._odom_failures = 0
        self._odom_timeouts = 0
        self._odom_source = "none"
        # Background odometry sampler (odom_sample_hz): reads the movement
        # sensor at a steady rate on the module loop, apart from the SLAM tick,
        # and sums the gyro between real readings. The tick takes the newest
        # sample. Off (0) reads once per tick through _poll_odom_wheels.
        self._sample_hz = (
            float(getattr(cfg, "odom_sample_hz", 0.0) or 0.0)
            if movement_sensor is not None
            else 0.0
        )
        self._sample_lock = threading.Lock()
        self._sampler: Optional[concurrent.futures.Future] = None
        self._sampler_closed = False
        self._sample_latest: Optional[conv.OdomReading] = None
        # Recent raw readings ``(when, reading)``, and the one last handed to
        # the SLAM tick: what navigation's pose moves on by between turns.
        self._sample_hist: deque = deque(maxlen=128)
        # Whether the robot leans enough to level 3D clouds by (``lean_now``).
        self._leveling = False
        self._lean_asked = False
        # Capture stamps from lidar drivers (``_stamped_capture``).
        self._stamp_stats: dict[str, deque] = {}
        self._stamp_used: set[str] = set()
        self._stamp_rejected: set[str] = set()
        # The arc each SLAM lidar's returns have come from (``coverage_debug``).
        self._coverage: dict[str, ScanCoverage] = {}
        self._sample_taken: Optional[tuple[float, conv.OdomReading]] = None
        self._sample_seq = 0
        self._sample_taken_seq = 0
        self._sample_read_at: Optional[float] = None  # read in flight since
        self._sample_prev_t: Optional[float] = None
        self._sample_prev_vtheta = 0.0
        self._sample_yaw = 0.0
        self._sample_max_gap_s = 0.0
        self._heading_failures = 0
        # The heading sensor's get_properties(), fetched once.
        self._heading_props = None
        self._imu_shm: Optional[imushm.Reader] = None
        if cfg.imu_shm_name:
            try:
                self._imu_shm = imushm.Reader(
                    cfg.imu_shm_name,
                    region_size=int(cfg.imu_shm_region_size),
                )
                self._log(f"builtin SLAM reading IMU shm {cfg.imu_shm_name}")
            except Exception as exc:  # noqa: BLE001
                self._log(f"IMU shm open failed ({cfg.imu_shm_name}): {exc}")
                self._imu_shm = None

    def _log(self, msg: str) -> None:
        if self._logger is not None:
            try:
                self._logger(msg)
            except Exception:  # noqa: BLE001
                pass

    def _run(self, coro, timeout: float = 2.0):
        if self._loop.is_closed():
            if asyncio.iscoroutine(coro):
                coro.close()
            raise RuntimeError("event loop is closed")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            fut.cancel()
            raise

    # Do not hammer the lidar faster than it can publish a revolution.
    _SCAN_MIN_REFETCH_S = 0.04
    # How long the very first turn waits for the first scan. Later turns never
    # wait: they take a finished read and start the next one.
    _LIDAR_RPC_WAIT_S = 0.05
    # How long a status probe waits for its own read of one lidar.
    _LIDAR_PROBE_WAIT_S = 2.0
    # After a read that brought no new frame from any lidar, wait this long
    # before the next: the lidars had not published one yet.
    _LIDAR_NOTHING_NEW_WAIT_S = 0.05
    # Abandon a read that has not finished (dead camera / lidar). The next
    # tick starts a fresh call instead of waiting on the wedged one.
    _LIDAR_RPC_STUCK_S = 5.0

    def get_scan(
        self, max_age_s: float = 2.0, *, fresh: bool = False
    ) -> Optional[conv.LaserScan2D]:
        """Latest merged 2D scan.

        ``fresh=False`` (nav/costmap consumers): reuse the cached scan while it
        is younger than ``max_age_s``.

        ``fresh=True`` (SLAM engine): always re-fetch (rate-limited to the lidar
        period) so the scan is captured at the same time as the odom/heading it
        is paired with. Re-using one scan for ``max_age_s`` while the heading
        prior kept rotating smeared every wall into a ring during turns. The
        same object is returned while the lidar content has not changed, so the
        caller can skip matching/inserting a scan it already consumed.

        Sensors with ``obstacles_only=true`` are omitted (nav costmap reads them
        via ViamWorldIO instead). Depth cameras (``camera_optical``) are read
        for mapping bands but left out of this merged scan, so they cannot
        move the pose. A camera-only robot still matches on those scans.
        """
        if not self._mounts_ready:
            return None
        now = time.monotonic()
        cached = self._scan_cache
        if cached is not None:
            age = now - self._scan_cache_at
            if not fresh and age <= max_age_s:
                return cached
            if fresh and now - self._scan_fetch_at < self._SCAN_MIN_REFETCH_S:
                return cached if age <= max_age_s else None
        lidars: Sequence[LidarConfig] = self._cfg.lidars
        if not lidars:
            return self._stale_or_none(max_age_s, now, fresh)
        self._scan_fetch_at = now
        frames = []
        match = []
        captured = []
        scans = self._read_lidar_scans(
            [lidar for lidar in lidars if not lidar.obstacles_only],
            max_age_s=max_age_s,
        )
        for lidar in lidars:
            scan = None if lidar.obstacles_only else scans.get(lidar.name)
            if scan is None:
                continue
            self._note_coverage(lidar, scan)
            frames.append((lidar, scan))
            captured.append(self._read_captured_at.get(lidar.name, now))
            if lidar.cloud_frame != CLOUD_FRAME_CAMERA_OPTICAL:
                match.append(scan)
        self._mapping_frames = frames
        if not match:
            match = [scan for _, scan in frames]
        captured_at = sum(captured) / len(captured) if captured else now
        if not match:
            # An in-flight read is not a dropout. Only a finished miss (camera
            # down, empty cloud) should let the next identical frame count
            # as a new observation.
            if not self._lidar_pending:
                self._scan_had_gap = True
            return self._stale_or_none(max_age_s, now, fresh)
        merged = (
            match[0]
            if len(match) == 1
            else conv.merge_scans(match, self._cfg.scan_bins)
        )
        key = _scan_content_key(merged)
        if cached is not None and key == self._scan_cache_key:
            age = now - self._scan_cache_at
            if age <= max_age_s:
                # Same revolution, still fresh: keep the object so SLAM does
                # not match one spin's scan at every new heading.
                self._scan_had_gap = False
                return cached
            if self._scan_had_gap:
                # Dropout, then the driver replayed that cloud. It is a new
                # observation — a distinct object so localization resumes.
                merged = replace(merged)
                self._scan_cache = merged
                self._scan_cache_key = key
                self._scan_cache_at = now
                self._scan_captured_at = min(captured_at, now)
                self._scan_had_gap = False
                return merged
            return None
        self._scan_cache = merged
        self._scan_cache_key = key
        self._scan_cache_at = now
        self._scan_captured_at = min(captured_at, now)
        self._scan_had_gap = False
        return merged

    def _stale_or_none(
        self, max_age_s: float, now: float, fresh: bool
    ) -> Optional[conv.LaserScan2D]:
        cached = self._scan_cache
        if not fresh:
            # Legacy nav behaviour: last known scan is better than nothing.
            return cached
        if cached is not None and now - self._scan_cache_at <= max_age_s:
            return cached
        return None

    def scan_age_s(self) -> float:
        """Seconds since the current cached scan content was first seen."""
        if self._scan_cache is None:
            return float("nan")
        return max(0.0, time.monotonic() - self._scan_cache_at)

    def mapping_frames(self) -> list:
        """Per-sensor scans from the last ``get_scan`` read.

        Includes depth cameras omitted from the match scan. ``obstacles_only``
        sensors are still absent.
        """
        return list(self._mapping_frames)

    def scan_captured_at(self) -> float:
        """Monotonic time the current cached scan was captured (NaN if none)."""
        if self._scan_cache is None:
            return float("nan")
        return self._scan_captured_at

    # A lean older than this is not used to level a cloud.
    _LEAN_MAX_AGE_S = 1.0

    def lean_now(self) -> Optional[Tuple[float, float]]:
        """The robot's ``(roll, pitch)`` from the newest odometry sample, to level 3D clouds by.

        ``None`` when ``level_3d_clouds`` is off, the movement sensor reports no
        orientation, its newest sample is older than ``_LEAN_MAX_AGE_S``, or the
        robot is not leaning enough to level by (``conv.keeps_leveling``).
        """
        if not getattr(self._cfg, "level_3d_clouds", True):
            return None
        if self._lean_sensor is not None:
            # The lean sensor's own reading: it does not wait on odometry.
            with self._sample_lock:
                last = self._lean_last
                leveling = self._leveling
            if last is None or time.monotonic() - last[0] > self._LEAN_MAX_AGE_S:
                return None
            if not leveling:
                return None
            return float(last[1][0]), float(last[1][1])
        with self._sample_lock:
            newest = self._sample_hist[-1] if self._sample_hist else None
        if newest is None or time.monotonic() - newest[0] > self._LEAN_MAX_AGE_S:
            return None
        reading = newest[1]
        if reading.roll is None or reading.pitch is None or not self._leveling:
            return None
        return float(reading.roll), float(reading.pitch)

    # A driver's stamp is believed only when it makes the sweep's middle this
    # old when the reply came: GetPointCloud returns the newest finished scan,
    # so a 10 Hz lidar's is 0.05-0.15 s old. Outside the window the clocks
    # disagree, and the read time stands in, as for a driver without stamps.
    _STAMP_AGE_S = (-0.05, 0.5)

    def _stamped_capture(
        self, name: str, raw: bytes, got_mono: float, got_wall: float
    ) -> Optional[float]:
        """``time.monotonic`` of the sweep's middle by the driver's stamp, or None.

        Polling, the read time is up to a scan period after the sweep, plus
        the sweep: on an AgiBot X2 that put the scans about 0.1 s late
        against odometry, and correcting a recording of it by that much cut
        SLAM's median position error from 2.7-7 m to 0.5-0.8 m.
        """
        try:
            middle = conv.pcd_sweep_middle_s(raw)
        except Exception:  # noqa: BLE001
            middle = None
        if middle is None:
            return None
        age = got_wall - middle
        stats = self._stamp_stats.setdefault(name, deque(maxlen=50))
        stats.append(age)
        lo, hi = self._STAMP_AGE_S
        if not lo <= age <= hi:
            if name not in self._stamp_rejected:
                self._stamp_rejected.add(name)
                self._log(
                    f"lidar {name}: its capture stamp says the scan is "
                    f"{age * 1000:.0f} ms old, outside {lo * 1000:.0f}..{hi * 1000:.0f} ms; "
                    "its clock and this one disagree, so its scans keep the read time"
                )
            return None
        if name not in self._stamp_used:
            self._stamp_used.add(name)
            self._log(
                f"lidar {name}: timing scans by the driver's capture stamp "
                f"(sweep middle {age * 1000:.0f} ms before the reply)"
            )
        return min(got_mono - age, got_mono)

    def stamp_debug(self) -> dict:
        """Per lidar: how old its stamps say its scans were when they came (ms)."""
        out = {}
        for name, ages in list(self._stamp_stats.items()):
            if not ages:
                continue
            ms = np.asarray(ages, dtype=float) * 1000.0
            lo, hi = self._STAMP_AGE_S
            out[name] = {
                "last_age_ms": round(float(ms[-1]), 1),
                "min_age_ms": round(float(ms.min()), 1),
                "median_age_ms": round(float(np.median(ms)), 1),
                "max_age_ms": round(float(ms.max()), 1),
                "used": bool(lo * 1000.0 <= ms[-1] <= hi * 1000.0),
            }
        return out

    def _note_coverage(self, lidar: LidarConfig, scan: conv.LaserScan2D) -> None:
        """Count where this scan's returns lie about the lidar's mount."""
        try:
            pts = scan.cloud_xy if scan.cloud_xy is not None else scan.to_points()
            coverage = self._coverage.get(lidar.name)
            if coverage is None:
                coverage = self._coverage[lidar.name] = ScanCoverage()
            coverage.add(
                pts,
                (lidar.x, lidar.y, lidar.z, lidar.theta, lidar.pitch, lidar.roll),
            )
        except Exception:  # noqa: BLE001
            # Only a status figure: never let it cost SLAM a scan.
            pass

    def coverage_debug(self) -> dict:
        """Per lidar: the arc its returns have come from (``ScanCoverage.arc``).

        A lidar is left out until enough scans have come to tell.
        """
        out = {}
        for name, coverage in list(self._coverage.items()):
            arc = coverage.arc()
            if arc is not None:
                out[name] = arc
        return out

    async def _read_lean_safely(self) -> Optional[Tuple[float, float]]:
        """The lean sensor's ``(roll, pitch)`` of base_link, or None (counted)."""
        from ..odom.tilt import GravityTilt

        sensor = self._lean_sensor
        try:
            accel, gyro = await asyncio.gather(
                sensor.get_linear_acceleration(), sensor.get_angular_velocity()
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - counted; no lean this sample
            self._lean_failures += 1
            return None
        mount = getattr(self._cfg, "lean_sensor_mount", None) or (0.0, 0.0, 0.0)
        rotation = conv._mount_rotation(*mount)  # noqa: SLF001
        if self._tilt is None:
            self._tilt = GravityTilt(rotation)
        else:
            self._tilt.set_rotation(rotation)
        # Viam's angular velocity is degrees per second.
        rates = [math.radians(float(getattr(gyro, k, 0.0) or 0.0)) for k in "xyz"]
        lean = self._tilt.update(
            [float(getattr(accel, k, 0.0) or 0.0) for k in "xyz"],
            rates,
            time.monotonic(),
        )
        self._lean_reads += 1
        self._lean_last = None if lean is None else (time.monotonic(), lean)
        if lean is not None:
            with self._sample_lock:
                self._leveling = conv.keeps_leveling(
                    self._leveling, float(lean[0]), float(lean[1])
                )
        recorder = self.recorder
        if recorder is not None:
            recorder.lean(time.monotonic(), accel, gyro)
        return lean

    def lean_debug(self) -> dict:
        """Where the lean comes from, what it is, and whether clouds are leveled by it."""
        name = getattr(self._cfg, "lean_sensor", None)
        out = {
            "source": name or (getattr(self._cfg, "movement_sensor", None) or "none"),
            "leveling": bool(self._leveling),
        }
        with self._sample_lock:
            newest = self._sample_hist[-1][1] if self._sample_hist else None
            last = self._lean_last
        if name and last is not None:
            out["roll_deg"] = round(math.degrees(float(last[1][0])), 2)
            out["pitch_deg"] = round(math.degrees(float(last[1][1])), 2)
            out["age_s"] = round(time.monotonic() - last[0], 3)
        elif (
            newest is not None and newest.roll is not None and newest.pitch is not None
        ):
            out["roll_deg"] = round(math.degrees(float(newest.roll)), 2)
            out["pitch_deg"] = round(math.degrees(float(newest.pitch)), 2)
        if name:
            out["reads"] = self._lean_reads
            out["failures"] = self._lean_failures
            mount = getattr(self._cfg, "lean_sensor_mount", None)
            if mount is not None:
                out["mount_deg"] = {
                    k: round(math.degrees(v), 2)
                    for k, v in zip(("theta", "pitch", "roll"), mount)
                }
        return out

    def _ask_for_lean(self) -> None:
        """Have the odometry reader fetch the orientation, which a wheel or leg
        odometry reader skips otherwise. Once, at the first 3D cloud."""
        if self._lean_asked or not getattr(self._cfg, "level_3d_clouds", True):
            return
        if self._lean_sensor is not None:
            # The lean comes from the lean sensor; the odometry's is not used.
            self._lean_asked = True
            return
        self._lean_asked = True
        want = getattr(self._odom_reader, "want_lean", None)
        if callable(want):
            want()

    def _pcd_to_scan(self, raw: bytes, lidar: LidarConfig) -> conv.LaserScan2D:
        pts = conv.parse_pcd(raw)
        max_pts = 4000 if lidar.obstacles_only else 0
        level = None
        if not conv.cloud_is_planar(pts):
            self._ask_for_lean()
            level = self.lean_now()
        pts = conv.prepare_lidar_point_cloud(
            pts,
            cloud_frame=lidar.cloud_frame,
            points_in_base_link=lidar.points_in_base_link,
            x=lidar.x,
            y=lidar.y,
            z=lidar.z,
            theta=lidar.theta,
            pitch=lidar.pitch,
            roll=lidar.roll,
            z_min=lidar.z_min,
            z_max=lidar.z_max,
            max_points=max_pts,
            footprint_length_m=lidar.footprint_length_m,
            footprint_width_m=lidar.footprint_width_m,
            footprint_radius_m=lidar.footprint_radius_m,
            self_filter=lidar.self_filter,
            level=level,
        )
        scan = conv.points_to_scan(
            pts,
            angle_min=-math.pi,
            angle_max=math.pi,
            num_bins=self._cfg.scan_bins,
            range_min=lidar.min_range,
            range_max=lidar.max_range,
        )
        scan.leveled = level is not None
        if pts.shape[0]:
            r = np.hypot(pts[:, 0], pts[:, 1])
            keep = (r >= lidar.min_range) & (r <= lidar.max_range)
            kept = pts[keep]
            scan.cloud_xy = np.ascontiguousarray(kept[:, :2], dtype=float)
            if kept.shape[1] >= 3:
                scan.cloud_xyz = np.ascontiguousarray(kept[:, :3], dtype=float)
        return scan

    def _try_shm_scan(
        self, lidar: LidarConfig, *, max_age_s: float
    ) -> Optional[conv.LaserScan2D]:
        if not lidar.shm_name or self._shm is None:
            return None
        age_limit = self._scan_max_age_s if self._scan_max_age_s > 0 else max_age_s
        got = self._shm.try_read(
            lidar.shm_name,
            lidar.shm_region_size,
            max_age_s=age_limit if age_limit > 0 else None,
        )
        if got is None:
            stats = self._shm.status().get(pcshm.normalize_name(lidar.shm_name), {})
            detail = stats.get("last_error") or "no complete frame"
            if lidar.shm_required or _shm_error_is_stale(detail):
                self._log(
                    f"lidar {lidar.name} shm {lidar.shm_name!r} unavailable: {detail}"
                )
                return None
            self._shm.note_fallback(lidar.shm_name)
            return None
        raw, age = got
        now = time.monotonic()
        self._read_captured_at[lidar.name] = now - max(0.0, float(age))
        recorder = self.recorder
        if recorder is not None:
            recorder.cloud(
                lidar.name,
                raw,
                sent=None,
                got=now,
                got_wall=time.time(),
                captured=self._read_captured_at[lidar.name],
                lidar=lidar,
            )
        return self._pcd_to_scan(raw, lidar)

    def _read_lidar_scans(
        self, lidars: Sequence[LidarConfig], *, max_age_s: float
    ) -> dict:
        """This turn's new scans, ``{lidar name: scan}``: shared memory first,
        then one background gRPC read of the rest (``_poll_lidars_grpc``)."""
        scans = {}
        over_grpc = []
        for lidar in lidars:
            self._lidar_pending.discard(lidar.name)
            shm_scan = self._try_shm_scan(lidar, max_age_s=max_age_s)
            if shm_scan is not None:
                scans[lidar.name] = shm_scan
            elif not (lidar.shm_name and lidar.shm_required):
                cam = self._cameras.get(lidar.name)
                if cam is not None:
                    over_grpc.append((cam, lidar))
        if over_grpc:
            scans.update(self._poll_lidars_grpc(over_grpc))
        return scans

    def _read_lidar_scan_sync(
        self, lidar: LidarConfig, *, max_age_s: float
    ) -> Optional[conv.LaserScan2D]:
        """One lidar's scan for a status probe: its own read, waited for.

        Separate from the reads the SLAM loop keeps in flight, so a probe
        neither takes a scan the loop is waiting on nor starts one it would.
        """
        shm_scan = self._try_shm_scan(lidar, max_age_s=max_age_s)
        if shm_scan is not None:
            return shm_scan
        if lidar.shm_name and lidar.shm_required:
            return None
        cam = self._cameras.get(lidar.name)
        if cam is None or self._loop.is_closed():
            return None
        fut = asyncio.run_coroutine_threadsafe(
            self._read_lidar_scan_grpc(cam, lidar), self._loop
        )
        try:
            return fut.result(timeout=self._LIDAR_PROBE_WAIT_S)
        except concurrent.futures.TimeoutError:
            _abandon_future(fut)
            return None
        except Exception:  # noqa: BLE001
            return None

    def _poll_lidars_grpc(self, pairs: list) -> dict:
        """Scans of the lidars read over gRPC, without holding up the turn.

        Every lidar is read together in one background read, one read at a
        time. A turn takes a finished read's scans and sends the next read at
        once; while a read is out, the turn gets nothing new from them and
        works on odometry, and the engine places the scan it does get from
        when that read was sent (``scan_captured_at``). Waiting here for each
        read had cost every turn up to 50 ms a lidar: on G2-Genie, with two
        Livox lidars whose reads take longer than that, 55 ms of a 155 ms
        turn. Only the very first read is waited for, briefly, so a robot
        with no scan yet gets one on its first turn.
        """
        now = time.monotonic()
        names = tuple(lidar.name for _cam, lidar in pairs)
        got: dict = {}
        slot = self._lidar_read
        if slot is None and now < self._next_lidar_read_at:
            self._lidar_pending.update(names)
            return {}
        if slot is not None:
            fut, sent, out_names = slot
            if fut.done():
                self._lidar_read = None
                got = self._take_lidar_read(fut, sent)
                if not got:
                    self._next_lidar_read_at = now + self._LIDAR_NOTHING_NEW_WAIT_S
                    self._lidar_pending.update(names)
                    return {}
            elif now - sent <= self._LIDAR_RPC_STUCK_S:
                self._lidar_pending.update(out_names)
                return {}
            else:
                _abandon_future(fut)
                self._lidar_read = None
                self._log(
                    f"lidar read of {', '.join(out_names)} stuck for "
                    f"{now - sent:.1f}s; retrying"
                )
        fut = self._send_lidar_read(pairs, now)
        if fut is None or got or self._scan_cache is not None:
            if fut is not None and not got:
                self._lidar_pending.update(names)
            return got
        try:
            fut.result(timeout=self._LIDAR_RPC_WAIT_S)
        except concurrent.futures.TimeoutError:
            # Not the builtin TimeoutError before Python 3.11. Caught as that
            # on a D2 Max (Python 3.10), this timeout fell to the branch
            # below: the read was forgotten, each turn sent another, and no
            # scan ever arrived.
            self._lidar_pending.update(names)
            return {}
        except Exception:  # noqa: BLE001
            self._lidar_read = None
            return {}
        self._lidar_read = None
        got = self._take_lidar_read(fut, now)
        self._send_lidar_read(pairs, time.monotonic())
        return got

    def _send_lidar_read(
        self, pairs: list, now: float
    ) -> Optional[concurrent.futures.Future]:
        if self._loop.is_closed():
            return None
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self._read_lidars_grpc(list(pairs)), self._loop
            )
        except Exception:  # noqa: BLE001
            return None
        self._lidar_read = (fut, now, tuple(lidar.name for _cam, lidar in pairs))
        return fut

    def _take_lidar_read(self, fut: concurrent.futures.Future, sent: float) -> dict:
        """The read's new scans; a lidar's frame seen before is left out."""
        try:
            scans = fut.result()
        except Exception:  # noqa: BLE001
            return {}
        got = {}
        for name, scan in scans.items():
            if scan is None:
                continue
            key = _scan_content_key(scan)
            if self._lidar_content.get(name) == key:
                continue
            self._lidar_content[name] = key
            self._read_captured_at[name] = (
                sent if scan.captured_at is None else scan.captured_at
            )
            got[name] = scan
        return got

    async def _read_lidars_grpc(self, pairs: list) -> dict:
        """Read every lidar in ``pairs`` at once: ``{name: scan or None}``."""
        scans = await asyncio.gather(
            *(self._read_lidar_scan_grpc(cam, lidar) for cam, lidar in pairs),
            return_exceptions=True,
        )
        return {
            lidar.name: None if isinstance(scan, BaseException) else scan
            for (_cam, lidar), scan in zip(pairs, scans)
        }

    async def _read_lidar_scan_grpc(
        self, cam, lidar: LidarConfig
    ) -> Optional[conv.LaserScan2D]:
        timeout = 1.0
        scan_source = lidar.scan_source
        name = lidar.name

        async def _from_point_cloud() -> Optional[conv.LaserScan2D]:
            sent = time.monotonic()
            data = await read_point_cloud(
                cam,
                lidar,
                timeout=timeout,
                refused=self._crop_refused,
                strikes=self._crop_strikes,
                log=self._log,
                stamp=bool(getattr(self._cfg, "lidar_capture_stamps", True)),
            )
            got_mono, got_wall = time.monotonic(), time.time()
            raw = data[0] if isinstance(data, tuple) else data
            lidar_feed.publish(name, raw, sent)
            scan = await asyncio.get_running_loop().run_in_executor(
                self._parse_pool, self._pcd_to_scan, raw, lidar
            )
            if scan is not None:
                scan.captured_at = self._stamped_capture(name, raw, got_mono, got_wall)
            recorder = self.recorder
            if recorder is not None:
                recorder.cloud(
                    name,
                    raw,
                    sent=sent,
                    got=got_mono,
                    got_wall=got_wall,
                    captured=None if scan is None else scan.captured_at,
                    lidar=lidar,
                )
            return scan

        async def _from_get_laser_scan() -> Optional[conv.LaserScan2D]:
            raw_payload = await cam.do_command({"command": "get_laser_scan"})
            payload = (
                struct_to_dict(raw_payload)
                if not isinstance(raw_payload, dict)
                else raw_payload
            )
            mir_pts = conv.points_from_mir_laser_scan_payload(
                payload, mount=conv.Pose2D(lidar.x, lidar.y, lidar.theta)
            )
            if mir_pts.sensor_scan is not None and conv.scan_has_returns(
                mir_pts.sensor_scan
            ):
                return mir_pts.sensor_scan
            if mir_pts.base_link.size > 0:
                return conv.points_to_scan(
                    mir_pts.base_link,
                    angle_min=-math.pi,
                    angle_max=math.pi,
                    num_bins=self._cfg.scan_bins,
                    range_min=lidar.min_range,
                    range_max=lidar.max_range,
                )
            return None

        if scan_source == LIDAR_SCAN_POINT_CLOUD or name in self._skip_get_laser_scan:
            try:
                return await _from_point_cloud()
            except Exception:  # noqa: BLE001
                return None

        if scan_source == LIDAR_SCAN_GET_LASER_SCAN:
            try:
                return await _from_get_laser_scan()
            except Exception:  # noqa: BLE001
                return None

        # auto
        try:
            return await _from_get_laser_scan()
        except Exception as exc:  # noqa: BLE001
            if _get_laser_scan_not_implemented(exc):
                self._skip_get_laser_scan.add(name)
            else:
                self._log(f"lidar {name} get_laser_scan failed: {exc}")
        try:
            return await _from_point_cloud()
        except Exception:  # noqa: BLE001
            return None

    # Wait this long for an in-flight wheel read so scan + odom stay paired on
    # a healthy loop (RPC normally returns in a few ms).
    _ODOM_WAIT_S = 0.08
    # An in-flight read older than this is presumed wedged; cancel and retry.
    _ODOM_STUCK_S = 5.0

    def _poll_odom_wheels(self) -> Optional[conv.OdomReading]:
        """Latest wheel sample without stalling the caller on a busy loop."""
        if self._loop.is_closed():
            return None
        now = time.monotonic()
        fut = self._odom_fut
        if (
            fut is not None
            and not fut.done()
            and now - self._odom_fut_at > self._ODOM_STUCK_S
        ):
            fut.cancel()
            self._odom_timeouts += 1
            fut = None
        if fut is None:
            try:
                fut = asyncio.run_coroutine_threadsafe(
                    self._read_odom_wheels(), self._loop
                )
            except Exception:  # noqa: BLE001
                self._odom_failures += 1
                return None
            self._odom_fut = fut
            self._odom_fut_at = now
        try:
            sample = fut.result(timeout=self._ODOM_WAIT_S)
        except concurrent.futures.TimeoutError:
            # Leave it running; collect on a later tick.
            self._odom_misses += 1
            return None
        except (concurrent.futures.CancelledError, asyncio.CancelledError):
            self._odom_fut = None
            return None
        except Exception:  # noqa: BLE001
            self._odom_fut = None
            self._odom_failures += 1
            return None
        self._odom_fut = None
        self._odom_reads += 1
        self._odom_last_ok_at = time.monotonic()
        return sample

    def odom_status(self) -> dict:
        """Wheel-odom read health for SLAM diagnostics."""
        now = time.monotonic()
        fut = self._odom_fut
        out: dict = {
            "source": self._odom_source,
            "reads": self._odom_reads,
            "misses": self._odom_misses,
            "failures": self._odom_failures,
            "timeouts": self._odom_timeouts,
            "inflight_s": (
                round(now - self._odom_fut_at, 3)
                if fut is not None and not fut.done()
                else 0.0
            ),
            "age_s": (
                round(now - self._odom_last_ok_at, 3)
                if self._odom_last_ok_at is not None
                else None
            ),
        }
        reader = self._odom_reader
        debug = getattr(reader, "debug_dict", None) if reader is not None else None
        if callable(debug):
            try:
                d = debug()
                out["last_sample_gap_s"] = d.get("last_sample_gap_s")
                out["gap_hold_events"] = d.get("gap_hold_events")
                if d.get("gyro") is not None:
                    out["gyro"] = d.get("gyro")
            except Exception:  # noqa: BLE001
                pass
        if self._sample_hz > 0.0:
            with self._sample_lock:
                read_at = self._sample_read_at
                out["inflight_s"] = (
                    round(now - read_at, 3) if read_at is not None else 0.0
                )
                out["sampler"] = {
                    "hz": self._sample_hz,
                    "running": self._sampler is not None and not self._sampler.done(),
                    "samples": self._sample_seq,
                    # Longest time between two readings since the last status.
                    "max_gap_s": round(self._sample_max_gap_s, 3),
                    "reads_heading": self._sampler_reads_heading(),
                    "heading_failures": self._heading_failures,
                }
                self._sample_max_gap_s = 0.0
        return out

    # Never integrate the gyro across more than this: past it the reading that
    # ends the gap says nothing about what the body did inside it.
    _SAMPLE_MAX_INTEGRATE_S = 3.0

    # A heading read slower than this is skipped for that sample: the wheel
    # reading still counts.
    _HEADING_READ_TIMEOUT_S = 1.0

    async def _read_heading_safely(self) -> Optional[tuple]:
        try:
            return await asyncio.wait_for(
                self._read_heading(), timeout=self._HEADING_READ_TIMEOUT_S
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - counted; the sample goes without it
            self._heading_failures += 1
            return None

    def _sampler_reads_heading(self) -> bool:
        """The sampler merges the heading sensor, not the tick.

        Fresh IMU shm is read on the tick as before: it never touches the
        event loop.
        """
        return (
            self._sample_hz > 0.0
            and self._heading is not None
            and self._imu_shm is None
        )

    def _take_sample(self) -> Optional[conv.OdomReading]:
        """The newest sampler reading not yet handed to the tick, else None."""
        self._ensure_sampler()
        with self._sample_lock:
            if (
                self._sample_latest is None
                or self._sample_seq == self._sample_taken_seq
            ):
                self._odom_misses += 1
                return None
            self._sample_taken_seq = self._sample_seq
            if self._sample_hist:
                self._sample_taken = self._sample_hist[-1]
            return self._sample_latest

    def odom_motion_since_taken(
        self, t: Optional[float] = None
    ) -> Optional[tuple[conv.Pose2D, float, float]]:
        """Odometry since the reading the SLAM tick last took, without taking any.

        Returns ``(motion, when, span)``: the body-frame motion from that
        reading to the newest one (or to monotonic time ``t``, between
        readings), the time it reaches, and how long after the taken reading
        that is. Both ends come from the sampler's own raw readings, so a
        heading the tick merged into its copy does not enter the motion.
        ``None`` without a sampler, before the tick has taken a reading, or
        for a ``t`` before it.
        """
        with self._sample_lock:
            taken = self._sample_taken
            hist = list(self._sample_hist)
        if taken is None or not hist or taken[1].pose is None:
            return None
        t0, first = taken
        if t is None:
            when, last = hist[-1]
        else:
            if t < t0:
                return None
            when, last = _sample_at(hist, min(float(t), hist[-1][0]))
        if last is None or last.pose is None or when < t0:
            return None
        motion = conv.compose_poses(conv.invert_pose(first.pose), last.pose)
        return motion, when, when - t0

    def _ensure_sampler(self) -> None:
        if self._sampler_closed or self._loop.is_closed():
            return
        sampler = self._sampler
        if sampler is not None and not sampler.done():
            return
        try:
            self._sampler = asyncio.run_coroutine_threadsafe(
                self._sample_loop(), self._loop
            )
        except Exception:  # noqa: BLE001
            self._odom_failures += 1

    async def _sample_loop(self) -> None:
        period = 1.0 / self._sample_hz
        loop = asyncio.get_running_loop()
        if self._sampler_started_at is None:
            self._sampler_started_at = time.monotonic()
        while not self._sampler_closed:
            started = loop.time()
            with self._sample_lock:
                self._sample_read_at = time.monotonic()
            heading = None
            lean = None
            try:
                # Odometry, heading and lean at the same time: one round trip,
                # and each is from the moment of the odometry. A failed
                # odometry read does not cost the lean: on an X2 whose
                # lidar-inertial odometry had died, the lean sensor kept
                # answering, but its readings were thrown away with the
                # failed odometry, the clouds were not leveled, and the
                # 5 degree lean painted the floor into the map.
                reads = [self._read_odom_wheels()]
                if self._sampler_reads_heading():
                    reads.append(self._read_heading_safely())
                if self._lean_sensor is not None:
                    reads.append(self._read_lean_safely())
                got = await asyncio.wait_for(
                    asyncio.gather(*reads, return_exceptions=True),
                    timeout=self._ODOM_STUCK_S,
                )
                for item in got:
                    if isinstance(item, asyncio.CancelledError):
                        raise item
                sample = got[0]
                if isinstance(sample, BaseException):
                    self._note_odom_error(sample)
                    sample = None
                if self._sampler_reads_heading():
                    heading = None if isinstance(got[1], BaseException) else got[1]
                if self._lean_sensor is not None:
                    lean = None if isinstance(got[-1], BaseException) else got[-1]
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                self._odom_timeouts += 1
                self._odom_last_error = "odometry read timed out"
                sample = None
            except Exception as exc:  # noqa: BLE001 - keep sampling; counted
                self._note_odom_error(exc)
                sample = None
            if sample is not None and heading is not None:
                sample = self._merge_heading(sample, heading)
            if sample is not None and self._lean_sensor is not None:
                # The lean sensor's lean, or none: never the odometry's,
                # which is another body's when a lean sensor is set.
                sample = replace(
                    sample,
                    roll=None if lean is None else lean[0],
                    pitch=None if lean is None else lean[1],
                )
            if sample is not None:
                self._record_sample(sample, time.monotonic())
            else:
                with self._sample_lock:
                    self._sample_read_at = None
            self._watch_pose_sensor()
            await asyncio.sleep(max(0.0, period - (loop.time() - started)))

    def _note_odom_error(self, exc: BaseException) -> None:
        self._odom_failures += 1
        text = str(exc).strip() or type(exc).__name__
        self._odom_last_error = text[:300]

    # With ``movement_sensor_pose``: no pose from the movement sensor for this
    # long is a lost pose sensor. Its sampler reads at 20 Hz; a few missed
    # reads are normal, a second of them is not.
    _POSE_SENSOR_LOST_S = 1.0

    def _trusts_pose_sensor(self) -> bool:
        return bool(getattr(self._cfg, "movement_sensor_pose", False)) and bool(
            getattr(self._cfg, "movement_sensor", None)
        )

    def pose_sensor_status(self) -> Optional[dict]:
        """Whether the trusted pose sensor answers; ``None`` without ``movement_sensor_pose``.

        ``state``: ``ok``, ``starting`` (no reading yet, within the first
        moments), or ``lost`` (no reading for ``_POSE_SENSOR_LOST_S``).
        SLAM holds painting and nav stops while it is ``lost``.
        """
        if not self._trusts_pose_sensor():
            return None
        now = time.monotonic()
        last_ok = self._odom_last_ok_at
        ref = last_ok if last_ok is not None else self._sampler_started_at
        if ref is None:
            state = "starting"
        elif now - ref <= self._POSE_SENSOR_LOST_S:
            state = "ok" if last_ok is not None else "starting"
        else:
            state = "lost"
        out = {
            "name": str(getattr(self._cfg, "movement_sensor", "") or ""),
            "state": state,
            "age_s": None if last_ok is None else round(now - last_ok, 3),
            "losses": self._pose_sensor_losses,
        }
        if state == "lost":
            since = self._pose_sensor_lost_since
            out["lost_s"] = None if since is None else round(now - since, 1)
            out["error"] = self._odom_last_error
        return out

    def _watch_pose_sensor(self) -> None:
        """Log once when the trusted pose sensor stops answering, and once when it is back."""
        status = self.pose_sensor_status()
        if status is None:
            return
        state = status["state"]
        if state == "starting" or state == self._pose_sensor_state:
            return
        self._pose_sensor_state = state
        if state == "lost":
            self._pose_sensor_lost_since = time.monotonic() - self._POSE_SENSOR_LOST_S
            self._pose_sensor_losses += 1
            self._log(
                f"pose sensor {status['name']!r} stopped answering "
                f"({status.get('error') or 'no reading'}): mapping holds painting "
                "and navigation stops until it is back"
            )
        else:
            since = self._pose_sensor_lost_since
            gone = "" if since is None else f" after {time.monotonic() - since:.0f} s"
            self._pose_sensor_lost_since = None
            self._log(f"pose sensor {status['name']!r} is answering again{gone}")

    def _record_sample(self, sample: conv.OdomReading, now: float) -> None:
        with self._sample_lock:
            self._sample_read_at = None
            if self._sample_prev_t is not None:
                gap = now - self._sample_prev_t
                self._sample_max_gap_s = max(self._sample_max_gap_s, gap)
                # Trapezoid between the two readings around the gap.
                span = min(gap, self._SAMPLE_MAX_INTEGRATE_S)
                self._sample_yaw += (
                    0.5 * (self._sample_prev_vtheta + float(sample.vtheta)) * span
                )
            self._sample_prev_t = now
            self._sample_prev_vtheta = float(sample.vtheta)
            self._sample_latest = replace(sample, yaw_integrated=self._sample_yaw)
            if (
                self._lean_sensor is None
                and sample.roll is not None
                and sample.pitch is not None
            ):
                # With a lean sensor, its own reads keep this
                # (``_read_lean_safely``), with or without odometry.
                self._leveling = conv.keeps_leveling(
                    self._leveling, float(sample.roll), float(sample.pitch)
                )
            self._sample_hist.append((now, self._sample_latest))
            self._sample_seq += 1
            self._odom_reads += 1
            self._odom_last_ok_at = now
            latest = self._sample_latest
        recorder = self.recorder
        if recorder is not None:
            recorder.odom(now, latest)

    def close(self) -> None:
        """Stop the odometry sampler and the lidar read in flight (SLAM rebuilt or closed)."""
        self._sampler_closed = True
        sampler, self._sampler = self._sampler, None
        if sampler is not None:
            # Thread-safe: cancels the task on the module loop.
            sampler.cancel()
        read, self._lidar_read = self._lidar_read, None
        if read is not None:
            _abandon_future(read[0])
            read[0].cancel()
        self._parse_pool.shutdown(wait=False, cancel_futures=True)
        recorder, self.recorder = self.recorder, None
        if recorder is not None:
            recorder.close()

    def odom_ready(self) -> Optional[bool]:
        """True when the sampler holds a reading ``get_odom`` has not handed out.

        ``None`` without a sampler (``get_odom`` then reads on the spot). SLAM's
        own process reads odometry when this says so, and otherwise once per
        turn of the engine, as the engine did here.
        """
        if self._movement is None or self._sample_hz <= 0.0:
            return None
        self._ensure_sampler()
        with self._sample_lock:
            return (
                self._sample_latest is not None
                and self._sample_seq != self._sample_taken_seq
            )

    def odom_taken_at(self) -> Optional[float]:
        """When the reading ``get_odom`` last returned was taken, if the sampler read it.

        The sampler reads on its own clock, so a reading can be up to a
        sampler period old when it is handed over.
        """
        return self._odom_taken_at

    def get_odom(self) -> Optional[conv.OdomReading]:
        # Prefer wheel/movement odometry when configured. IMU shm is a fallback
        # for IMU-only setups; it must not starve a velocity-only wheeled sensor
        # or skip the dedicated heading_sensor merge.
        self._odom_taken_at = None
        if self._movement is not None:
            sample = (
                self._take_sample()
                if self._sample_hz > 0.0
                else self._poll_odom_wheels()
            )
            if sample is not None and self._sample_hz > 0.0:
                taken = self._sample_taken
                self._odom_taken_at = None if taken is None else taken[0]
            elif sample is not None:
                # Without the sampler, each reading is taken here.
                recorder = self.recorder
                if recorder is not None:
                    recorder.odom(time.monotonic(), sample)
            if sample is not None:
                headed = (
                    sample
                    if self._sampler_reads_heading()
                    else self._apply_heading_prefer_shm(sample)
                )
                if headed is not None:
                    self._odom_source = "wheels"
                    return headed
        sample = self._odom_from_imu_shm()
        if sample is None:
            self._odom_source = "none" if self._movement is None else "wheels_pending"
            return None
        self._odom_source = (
            "imu_shm" if self._movement is None else "imu_shm_while_wheels_pending"
        )
        if sample.heading_rad is not None and self._heading is None:
            return sample
        headed = self._apply_heading_prefer_shm(sample)
        return headed if headed is not None else sample

    def _apply_heading_prefer_shm(
        self, sample: conv.OdomReading
    ) -> Optional[conv.OdomReading]:
        """Merge heading without touching the event loop when IMU shm is fresh."""
        if self._heading is None and self._imu_shm is None:
            return sample
        shm = self._apply_heading_from_shm(sample)
        if shm is not None:
            return shm
        if self._heading is None:
            return sample
        try:
            return self._run(self._apply_heading(sample), timeout=1.0)
        except Exception:  # noqa: BLE001
            return sample

    def _apply_heading_from_shm(
        self, sample: conv.OdomReading
    ) -> Optional[conv.OdomReading]:
        """Absolute yaw (+ gyro rate) from wit-imu shm — no gRPC / event loop."""
        reader = self._imu_shm
        if reader is None:
            return None
        try:
            frame = reader.read_latest(max_age_s=float(self._cfg.imu_shm_max_age_s))
        except Exception:  # noqa: BLE001
            return None
        if frame is None or frame.yaw is None:
            return None
        cfg = self._cfg
        now = time.monotonic()
        raw = float(frame.yaw)
        gz_rad_s = math.radians(float(frame.gz or 0.0))
        heading = raw
        if cfg.heading_sensor_invert:
            heading = conv.normalize_angle(-heading)
            gz_rad_s = -gz_rad_s
        if cfg.heading_sensor_yaw_deg:
            heading = conv.normalize_angle(
                heading - math.radians(cfg.heading_sensor_yaw_deg)
            )
        self._gyro_heading_rad = raw
        self._gyro_heading_t = now
        # Prefer Wit gyro rate over sparse wheel ω when the chassis is spinning.
        if abs(gz_rad_s) > 1e-4 or abs(sample.vtheta) < 1e-6:
            sample = conv.OdomReading(
                sample.vx,
                sample.vy,
                gz_rad_s,
                pose=sample.pose,
                heading_rad=sample.heading_rad,
                ax=sample.ax,
                ay=sample.ay,
                roll=sample.roll,
                pitch=sample.pitch,
            )
        sample = conv.merge_odom_heading(sample, heading)
        sync = getattr(self._odom_reader, "sync_heading", None)
        if callable(sync):
            sync(heading)
        self._heading_debug = {
            "source": "imu_shm",
            "heading_rad": heading,
            "heading_deg": round(math.degrees(heading), 3),
            "ahrs_yaw_deg": round(math.degrees(raw), 3),
            "ahrs_source": "imu_shm",
            "gyro_z_deg_s": round(math.degrees(gz_rad_s), 3),
        }
        return sample

    def _odom_from_imu_shm(self) -> Optional[conv.OdomReading]:
        reader = self._imu_shm
        if reader is None:
            return None
        try:
            frame = reader.read_latest(max_age_s=float(self._cfg.imu_shm_max_age_s))
        except Exception:  # noqa: BLE001
            return None
        if frame is None:
            return None
        cfg = self._cfg
        sample = conv.parse_odom_from_readings(
            {
                "angular_velocity": {"x": frame.gx, "y": frame.gy, "z": frame.gz},
                "linear_acceleration": {"x": frame.ax, "y": frame.ay, "z": frame.az},
                "orientation": {
                    "roll": frame.roll,
                    "pitch": frame.pitch,
                    "yaw": frame.yaw,
                },
            }
        )
        # SHM orientation is an absolute yaw prior for IMU-only odom.
        if sample.heading_rad is None and frame.yaw is not None:
            sample = conv.merge_odom_heading(sample, float(frame.yaw))
        if cfg.movement_sensor_upside_down:
            sample = conv.apply_sensor_upside_down(sample)
        if cfg.movement_sensor_yaw_deg:
            sample = conv.apply_sensor_mount_yaw(
                sample, math.radians(cfg.movement_sensor_yaw_deg)
            )
        return sample

    async def _apply_heading(self, sample: conv.OdomReading) -> conv.OdomReading:
        """Merge dedicated heading_sensor into ``sample``.

        Priority (``viam-modules/wit-motion`` API surfaces):

        1. Absolute orientation (``GetOrientation`` / readings euler yaw) → the
           heading prior, ``source`` = ``orientation_euler`` / ``orientation`` /
           ``readings`` / ``compass``.
        2. Only when no absolute orientation is readable: integrate
           ``GetAngularVelocity.z`` (deg/s) → ``source: gyro_integrated`` and
           use the gyro rate as odom ``vtheta``.

        ``gyro_z_deg_s`` is always reported for diagnostics when readable.
        """
        if self._heading is None:
            self._heading_debug = {"source": "none", "heading_rad": None}
            return sample
        return self._merge_heading(sample, await self._read_heading())

    async def _read_heading(self) -> tuple:
        """One heading-sensor reading: (now, turn rate, yaw, source, debug).

        The turn rate and the absolute yaw are asked at the same time, and the
        sensor's properties only once: on G2-Genie every call was a TF lookup,
        and four of them in a row had slowed odometry sampling from 20 Hz to 8.
        """
        from ..odom.source import read_typed_heading

        now = time.monotonic()
        if self._heading_props is None:
            try:
                self._heading_props = await self._heading.get_properties()
            except Exception:  # noqa: BLE001 - read_typed_heading asks again
                self._heading_props = None
        av, typed = await asyncio.gather(
            self._heading.get_angular_velocity(),
            read_typed_heading(self._heading, props=self._heading_props),
            return_exceptions=True,
        )
        gz_rad_s: Optional[float] = None
        if not isinstance(av, BaseException):
            # wit-motion / Viam: AngularVelocity is degrees/sec.
            gz_rad_s = math.radians(float(getattr(av, "z", 0.0) or 0.0))
        elif isinstance(av, asyncio.CancelledError):
            raise av
        if isinstance(typed, BaseException):
            if isinstance(typed, asyncio.CancelledError):
                raise typed
            return now, gz_rad_s, None, "none", {"heading_error": repr(typed)}
        ahrs_yaw, ahrs_source, heading_dbg = typed
        return now, gz_rad_s, ahrs_yaw, ahrs_source, dict(heading_dbg)

    def _merge_heading(
        self, sample: conv.OdomReading, reading: tuple
    ) -> conv.OdomReading:
        """Fold one ``_read_heading`` result into ``sample``."""
        cfg = self._cfg
        now, gz_rad_s, ahrs_yaw, ahrs_source, heading_dbg = reading
        if gz_rad_s is not None:
            heading_dbg["gyro_z_deg_s"] = round(math.degrees(gz_rad_s), 3)

        # ``raw`` is in the sensor frame; invert / yaw_deg are applied to the
        # output only, never folded back into the integrator state.
        if ahrs_yaw is not None:
            heading_dbg["ahrs_yaw_deg"] = round(math.degrees(ahrs_yaw), 3)
            heading_dbg["ahrs_source"] = ahrs_source
            raw = float(ahrs_yaw)
            source = ahrs_source
            # Keep the gyro fallback continuous with the absolute heading.
            self._gyro_heading_rad = raw
            self._gyro_heading_t = now
        elif gz_rad_s is not None:
            if self._gyro_heading_rad is None or self._gyro_heading_t is None:
                self._gyro_heading_rad = 0.0
            else:
                dt = max(0.0, min(now - self._gyro_heading_t, 0.5))
                self._gyro_heading_rad = conv.normalize_angle(
                    float(self._gyro_heading_rad) + gz_rad_s * dt
                )
            self._gyro_heading_t = now
            raw = float(self._gyro_heading_rad)
            source = "gyro_integrated"
            vtheta = -gz_rad_s if cfg.heading_sensor_invert else gz_rad_s
            sample = replace(sample, vtheta=vtheta)
        else:
            self._heading_debug = {
                "source": "none",
                "heading_rad": None,
                **heading_dbg,
            }
            return sample

        heading = raw
        if cfg.heading_sensor_invert:
            heading = conv.normalize_angle(-heading)
        if cfg.heading_sensor_yaw_deg:
            heading = conv.normalize_angle(
                heading - math.radians(cfg.heading_sensor_yaw_deg)
            )

        sample = conv.merge_odom_heading(sample, heading)
        sync = getattr(self._odom_reader, "sync_heading", None)
        if callable(sync):
            sync(heading)
        self._heading_debug = {
            "source": source,
            "heading_rad": heading,
            "heading_deg": round(math.degrees(heading), 3),
            **heading_dbg,
        }
        return sample

    async def _read_odom_wheels(self) -> conv.OdomReading:
        """Wheel / movement_sensor twist (+pose) without heading_sensor RPCs."""
        cfg = self._cfg
        if self._odom_reader is not None:
            sample = await self._odom_reader.read()
        else:
            sample = conv.parse_odom_from_readings(await self._movement.get_readings())
        if cfg.movement_sensor_upside_down:
            sample = conv.apply_sensor_upside_down(sample)
        if cfg.movement_sensor_yaw_deg:
            sample = conv.apply_sensor_mount_yaw(
                sample, math.radians(cfg.movement_sensor_yaw_deg)
            )
        return sample

    async def _read_odom(self) -> conv.OdomReading:
        return await self._apply_heading(await self._read_odom_wheels())

    def odom_debug(self) -> dict:
        """Raw typed-getter snapshot from the last odom read (if any)."""
        reader = self._odom_reader
        out: dict = {"source": "get_readings"}
        if reader is not None:
            debug = getattr(reader, "debug_dict", None)
            out = debug() if callable(debug) else {"source": "typed"}
        heading = dict(self._heading_debug)
        if heading:
            out = {**out, "heading": heading}
        return out

    def heading_debug(self) -> dict:
        """Last dedicated heading_sensor snapshot for ``sensor_probe``."""
        return dict(self._heading_debug)
