"""How long navigation's control loop waits on SLAM.

Replays a LILocBench run in real time through the SLAM engine with its own
threads running, as on a robot, while a loop shaped like navigation's control
tick runs at 10 Hz beside it. Each tick reads SLAM's pose, updates nav's local
costmap from the latest scan, and runs the footprint guard's checks; the
global costmap is rebuilt from SLAM's map every 5 s. On a robot, navigation
sends a base command at the end of each tick, so the time between tick ends is
how long the base runs on its last command.

Reports those gaps (median, 95th and 99th percentile, maximum, and how many
passed 0.5 s and 1.0 s), how long the tick's own work took, and how much SLAM
got done (its turns and their timing, loop closures). Run it on two checkouts
to compare them; it uses SLAM in its own process when the checkout has one
(``src.slam_builtin.process_host``), else SLAM in this process.

    python tools/bench_nav_latency.py --data ~/datasets/lilocbench \
        --sequence mapping --seconds 120 --out result.json
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODE_MAPPING  # noqa: E402
from src.geom import conversions as conv  # noqa: E402
from src.nav.control.footprint_guard import (  # noqa: E402
    FootprintGuard,
    GuardConfig,
    scan_to_world_points,
)
from src.nav.planning.costmap import (  # noqa: E402
    build_costmap,
    occupancy_from_map_dict,
)
from src.nav.planning.local_costmap import (  # noqa: E402
    LocalCostmap,
    LocalCostmapConfig,
)
from src.nav.stores.maps import MapStore  # noqa: E402
from tools.vision_eval.lilocbench import LilocSequence  # noqa: E402
from tools.vision_eval.replay import _slam_config, align_se2  # noqa: E402

NAV_HZ = 10.0
GLOBAL_COSTMAP_PERIOD_S = 5.0


def lift_to_3d(
    scan: conv.LaserScan2D,
    rng: np.random.Generator,
    heights: int = 12,
    keep: float = 0.7,
) -> conv.LaserScan2D:
    """The 2D scan as a 3D lidar would see the same walls: a column per point.

    Each return is repeated at ``heights`` heights from 0.2 to 1.9 m, a
    ``keep`` share kept at random as a sparse 3D lidar returns them. SLAM then
    does its per-height work (height bands, matching on the whole cloud) as it
    does for a robot with 3D lidars.
    """
    xy = scan.to_points()
    if xy.size == 0:
        return scan
    levels = np.linspace(0.2, 1.9, int(heights))
    n, k = len(xy), len(levels)
    xyz = np.column_stack([np.repeat(xy, k, axis=0), np.tile(levels, n)])
    if keep < 1.0:
        xyz = xyz[rng.random(len(xyz)) < keep]
    scan.cloud_xyz = xyz
    scan.cloud_xy = xyz[:, :2].copy()
    return scan


class RealtimeSensors:
    """The recording's scans and odometry, released at the speed of the wall clock."""

    def __init__(
        self,
        seq: LilocSequence,
        t0: float,
        speed: float = 1.0,
        lidar3d: bool = False,
        heights: int = 12,
        keep: float = 0.7,
    ) -> None:
        self._seq = seq
        self._t0 = float(t0)
        self._speed = float(speed)
        self._lidar3d = bool(lidar3d)
        self._heights, self._keep = int(heights), float(keep)
        self._rng = np.random.default_rng(0)
        self._wall0 = time.monotonic()
        self._odom_t, self._odom_pose, self._odom_twist = seq.odometry()
        self._lock = threading.Lock()
        self._scan: Optional[conv.LaserScan2D] = None
        self._scan_taken = float("nan")
        self._taken_i: Optional[int] = None

    def stamp(self) -> float:
        return self._t0 + (time.monotonic() - self._wall0) * self._speed

    def _wall(self, stamp: float) -> float:
        return self._wall0 + (float(stamp) - self._t0) / self._speed

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        del fresh
        stamp = self.stamp()
        with self._lock:
            _, taken = self._seq.scan_before(stamp)
            if not math.isfinite(taken) or stamp - taken > float(max_age_s):
                return None
            if taken != self._scan_taken:
                # A new object per scan: the engine tells scans apart by identity.
                scan = self._seq.scan(taken)
                if self._lidar3d and scan is not None:
                    scan = lift_to_3d(scan, self._rng, self._heights, self._keep)
                self._scan, self._scan_taken = scan, taken
            return self._scan

    def scan_captured_at(self) -> float:
        return self._wall(self._scan_taken)

    def mapping_frames(self) -> list:
        """The lidar frames behind the latest scan, for SLAM's per-height work."""
        with self._lock:
            scan = self._scan
        if scan is None or getattr(scan, "cloud_xyz", None) is None:
            return []
        return [("front", scan)]

    def _odom_index(self, stamp: float) -> int:
        return int(np.searchsorted(self._odom_t, stamp, side="right")) - 1

    def odom_taken_at(self) -> Optional[float]:
        """When the reading ``get_odom`` last returned was taken (wall clock)."""
        i = self._taken_i
        return None if i is None else self._wall(self._odom_t[i])

    def odom_motion_since_taken(self, t: Optional[float] = None):
        """Odometry from the reading ``get_odom`` last returned to now (or ``t``)."""
        i0 = self._taken_i
        if i0 is None:
            return None
        stamp = (
            self.stamp() if t is None else self._t0 + (t - self._wall0) * self._speed
        )
        i1 = self._odom_index(stamp)
        if i1 < i0:
            return None
        a = conv.Pose2D(*(float(v) for v in self._odom_pose[i0]))
        b = conv.Pose2D(*(float(v) for v in self._odom_pose[i1]))
        when = self._wall(self._odom_t[i1])
        motion = conv.compose_poses(conv.invert_pose(a), b)
        return motion, when, when - self._wall(self._odom_t[i0])

    def get_odom(self) -> Optional[conv.OdomReading]:
        i = self._odom_index(self.stamp())
        if i < 0:
            return None
        self._taken_i = i
        x, y, yaw = self._odom_pose[i]
        vx, vy, wz = self._odom_twist[i]
        return conv.OdomReading(
            float(vx),
            float(vy),
            float(wz),
            pose=conv.Pose2D(float(x), float(y), float(yaw)),
        )


class InProcessSlam:
    """SLAM's engine and threads in this process (as on main)."""

    where = "in_process"

    def __init__(self, cfg, sensors, store, map_dir, logs: List[str]) -> None:
        from src.slam_builtin.engine import BuiltinSlamEngine

        self.engine = BuiltinSlamEngine(
            cfg, sensors, store, logger=logs.append, rate_hz=cfg.tick_rate_hz()
        )
        self.engine.configure_mode(MODE_MAPPING, map_dir)
        self.engine.start()

    def pose_now(self) -> conv.Pose2D:
        return self.engine.get_pose_now()

    def map(self) -> Optional[dict]:
        return self.engine.get_map()

    def diagnostics(self) -> dict:
        return self.engine.diagnostics()

    def stop(self) -> None:
        self.engine.stop()


class NoSlam:
    """No SLAM at all: the control run for what the nav loop costs alone."""

    where = "none"

    def pose_now(self) -> conv.Pose2D:
        return conv.Pose2D(0.0, 0.0, 0.0)

    def map(self) -> Optional[dict]:
        return None

    def diagnostics(self) -> dict:
        return {}

    def stop(self) -> None:
        pass


def start_slam(cfg, sensors, store, map_dir, logs: List[str], *, enabled=True):
    """SLAM in its own process when this checkout has one, else in this process."""
    if not enabled:
        return NoSlam()
    try:
        from src.slam_builtin.process_host import RemoteEngine
    except ImportError:
        return InProcessSlam(cfg, sensors, store, map_dir, logs)
    return OwnProcessSlam(RemoteEngine, cfg, sensors, store, map_dir, logs)


class OwnProcessSlam(InProcessSlam):
    """SLAM's engine in its own process, through ``RemoteEngine``."""

    where = "own_process"

    def __init__(self, remote_cls, cfg, sensors, store, map_dir, logs) -> None:
        self.engine = remote_cls(
            cfg, sensors, store, logger=logs.append, rate_hz=cfg.tick_rate_hz()
        )
        self.engine.configure_mode(MODE_MAPPING, map_dir)
        self.engine.start()

    def diagnostics(self) -> dict:
        diag = dict(self.engine.diagnostics())
        diag["process_restarts"] = self.engine.restarts
        return diag


class NavLikeLoop:
    """Navigation's per-tick work at 10 Hz: pose, local costmap, guard."""

    def __init__(self, slam, sensors: RealtimeSensors) -> None:
        self._slam = slam
        self._sensors = sensors
        self._local = LocalCostmap(
            LocalCostmapConfig(robot_radius_m=0.35, inflation_radius_m=0.55)
        )
        self._guard = FootprintGuard(GuardConfig(length_m=0.72, width_m=0.59))
        self._global_occ = None
        self._global_costs = None
        self._global_at = -math.inf
        self.ends: List[float] = []
        self.work: List[float] = []
        # (recording stamp, pose nav used) per tick, for the trajectory error.
        self.poses: List[Tuple[float, conv.Pose2D]] = []
        self.global_rebuilds: List[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="nav-like", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)

    def _refresh_global(self, now: float) -> None:
        if now - self._global_at < GLOBAL_COSTMAP_PERIOD_S:
            return
        self._global_at = now
        data = self._slam.map()
        if not data:
            return
        t = time.perf_counter()
        occ = occupancy_from_map_dict(data)
        self._global_costs = build_costmap(
            occ, inflation_radius_m=0.55, robot_radius_m=0.35
        )
        self._global_occ = occ
        self.global_rebuilds.append(time.perf_counter() - t)

    def _tick(self) -> None:
        now = time.monotonic()
        pose = self._slam.pose_now()
        self.poses.append((self._sensors.stamp(), pose))
        scan = self._sensors.get_scan()
        self._refresh_global(now)
        self._local.update(
            pose,
            scan,
            global_occ=self._global_occ,
            global_costs=self._global_costs,
            mapping=True,
        )
        pts = scan_to_world_points(pose, scan)
        guard = self._guard
        guard.free_distance(pose, 0.3, 0.0, pts, guard.cfg.horizon_m)
        guard.free_rotation(pose, 1.0, pts)
        guard.free_rotation(pose, -1.0, pts)
        target = conv.Pose2D(
            pose.x + 2.0 * math.cos(pose.theta),
            pose.y + 2.0 * math.sin(pose.theta),
            0.0,
        )
        guard.best_forward_arc(pose, pts, target, guard.cfg.horizon_m, 0.0)

    def _run(self) -> None:
        period = 1.0 / NAV_HZ
        while not self._stop.is_set():
            began = time.monotonic()
            t = time.perf_counter()
            self._tick()
            self.work.append(time.perf_counter() - t)
            # Navigation's base command goes out here.
            self.ends.append(time.monotonic())
            time.sleep(max(0.0, period - (time.monotonic() - began)))


def _cpu_seconds(who: int) -> float:
    use = resource.getrusage(who)
    return float(use.ru_utime + use.ru_stime)


def _percentiles(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float) * 1000.0
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "p99_ms": round(float(np.percentile(arr, 99)), 1),
        "max_ms": round(float(arr.max()), 1),
    }


class _StampedLog(list):
    """SLAM's log lines, each with the recording time it was written at."""

    clock = None

    def append(self, msg) -> None:
        at = self.clock() if self.clock is not None else float("nan")
        super().append(f"{at:7.1f}s {msg}")


def trajectory_error(
    seq: LilocSequence, poses: List[Tuple[float, conv.Pose2D]], skip_s: float = 10.0
) -> Dict[str, float]:
    """Position error of the poses navigation used, against ground truth.

    The SLAM map has its own origin: the trajectory is laid on ground truth
    with one rigid fit, then compared point by point. The first ``skip_s``
    seconds (the map just starting) are left out.
    """
    if not poses:
        return {}
    t_first = poses[0][0]
    est, truth = [], []
    for stamp, pose in poses:
        if stamp - t_first < skip_s:
            continue
        gt = seq.gt_pose(stamp)
        if gt is None:
            continue
        est.append((pose.x, pose.y))
        truth.append((gt.x, gt.y))
    if len(est) < 10:
        return {}
    est_xy, truth_xy = np.asarray(est), np.asarray(truth)
    rot, trans, _ = align_se2(est_xy, truth_xy)
    err = np.linalg.norm(est_xy @ rot.T + trans - truth_xy, axis=1)
    stamps = np.asarray([s for s, _ in poses if s - t_first >= skip_s])
    kept = [seq.gt_pose(s) is not None for s in stamps]
    since = stamps[np.asarray(kept)] - t_first
    windows = []
    for start in np.arange(skip_s, float(since.max()), 30.0):
        sel = (since >= start) & (since < start + 30.0)
        if sel.any():
            windows.append(round(float(np.sqrt(np.mean(err[sel] ** 2))) * 100.0, 1))
    return {
        "rmse_cm": round(float(np.sqrt(np.mean(err**2))) * 100.0, 2),
        "p95_cm": round(float(np.percentile(err, 95)) * 100.0, 2),
        "max_cm": round(float(err.max()) * 100.0, 2),
        "samples": int(len(err)),
        # RMSE per 30 s of recording, to see when an error began.
        "rmse_cm_per_30s": windows,
    }


def run(
    data: Path,
    sequence: str,
    seconds: float,
    speed: float,
    start_s: float,
    lidar3d: bool = False,
    heights: int = 12,
    keep: float = 0.7,
    slam_enabled: bool = True,
) -> dict:
    seq = LilocSequence(data, sequence)
    stamps = seq.scan_stamps()
    t0 = float(stamps[0]) + float(start_s)
    seconds = min(float(seconds), (float(stamps[-1]) - t0) / float(speed))
    logs = _StampedLog()
    with tempfile.TemporaryDirectory(prefix="nav-bench-") as tmp:
        cfg = _slam_config(Path(tmp), vision=False)
        store = MapStore(tmp)
        handle = store.get_or_create_map("bench")
        store.set_active_map("bench")
        sensors = RealtimeSensors(seq, t0, speed, lidar3d, heights, keep)
        sensors.get_scan()  # load the lidar files before the clock matters
        sensors = RealtimeSensors(seq, t0, speed, lidar3d, heights, keep)
        logs.clock = lambda: sensors.stamp() - t0
        cpu0 = _cpu_seconds(resource.RUSAGE_SELF)
        slam = start_slam(cfg, sensors, store, handle.root, logs, enabled=slam_enabled)
        nav = NavLikeLoop(slam, sensors)
        wall0 = time.monotonic()
        nav.start()
        try:
            time.sleep(seconds)
        finally:
            nav.stop()
            diag = slam.diagnostics()
            slam.stop()
        wall = time.monotonic() - wall0
        # This process, and SLAM's own (counted once it has ended).
        cpu_here = _cpu_seconds(resource.RUSAGE_SELF) - cpu0
        cpu_slam = _cpu_seconds(resource.RUSAGE_CHILDREN)

    gaps = list(np.diff(nav.ends)) if len(nav.ends) > 1 else []
    loop = diag.get("loop_closure") or {}
    timing = diag.get("tick_timing") or {}
    return {
        "slam": getattr(slam, "where", "in_process"),
        "sequence": sequence,
        "seconds": round(wall, 1),
        "speed": speed,
        # CPU time used during the run, and as a share of one core.
        "cpu": {
            "this_process_s": round(cpu_here, 1),
            "slam_process_s": round(cpu_slam, 1),
            "cores": round((cpu_here + cpu_slam) / wall, 3) if wall else None,
        },
        "lidar3d": {"heights": heights, "keep": keep} if lidar3d else None,
        "nav": {
            "ticks": len(nav.ends),
            "ticks_per_s": round(len(nav.ends) / wall, 2) if wall else None,
            "gap": _percentiles(gaps),
            "gaps_over_0_5_s": int(sum(g > 0.5 for g in gaps)),
            "gaps_over_1_0_s": int(sum(g > 1.0 for g in gaps)),
            "work": _percentiles(nav.work),
            "global_costmap": _percentiles(nav.global_rebuilds),
            "trajectory_error": trajectory_error(seq, nav.poses)
            if slam_enabled
            else {},
        },
        "slam_work": {
            "tick_timing": {
                k: timing.get(k) for k in ("turns", "avg_ms", "p95_ms", "max_ms")
            },
            "keyframes": diag.get("keyframes"),
            "loop_closures": loop.get("closures"),
            "loop_attempts": loop.get("attempts"),
            "last_render_ms": loop.get("last_render_ms"),
            "process_restarts": diag.get("process_restarts"),
            "scan_reads": (diag.get("slam_process") or {}).get("scan_reads"),
        },
        "events": {
            name: sum(key in m for m in logs)
            for name, key in (
                ("stalls", "stalled"),
                ("rejected_odom_jumps", "rejected odom jump"),
                ("position_recovers", "position recover"),
                ("heading_recovers", "heading recover"),
                ("loop_rebuilds", "loop closure: rebuilt"),
                ("spins_dropped", "dropped mapping spin"),
            )
        },
        "logs": logs,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("~/datasets/lilocbench"))
    ap.add_argument("--sequence", default="mapping")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--start", type=float, default=0.0, help="skip into the run (s)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    ap.add_argument(
        "--lidar3d",
        action="store_true",
        help="lift scans to 3D so SLAM does its per-height work (as on G2-Genie)",
    )
    ap.add_argument(
        "--heights", type=int, default=12, help="3D lift: heights per point"
    )
    ap.add_argument(
        "--keep", type=float, default=0.7, help="3D lift: share of points kept"
    )
    ap.add_argument(
        "--no-slam", action="store_true", help="control run: the nav loop alone"
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--log-out", type=Path, default=None, help="SLAM's log lines")
    args = ap.parse_args(argv)
    result = run(
        args.data.expanduser(),
        args.sequence,
        args.seconds,
        args.speed,
        args.start,
        args.lidar3d,
        args.heights,
        args.keep,
        not args.no_slam,
    )
    logs = result.pop("logs")
    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n")
    if args.log_out is not None:
        args.log_out.write_text("\n".join(logs) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
