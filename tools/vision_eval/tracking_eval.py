"""Pose tracking in a known map, scored the way LILocBench scores localizers.

The benchmark paper (Trekel et al., IROS 2025, section IV-C) starts each
localizer near the true first pose of a run, in the dataset's occupancy map
(drawn from the mapping run with ground-truth poses), lets it track the whole
run, and compares every pose with ground truth in the map frame, with no
alignment: RMSE and maximum, and the share of poses within 5 and 10 cm and
within 2 and 4 degrees. Each method ran 10 times.

Here the SLAM engine runs in localizing mode on that map, on the recording's
clock, as ``replay_mapping`` runs it in mapping mode. A replay is
deterministic, so one run from the true first pose says how well it tracks.
Ten more start from poses drawn from the spread the paper samples its
particles from (0.2 m, 0.2 m, 10 degrees). That is a harder start than the
paper's: there the particles surround the true pose, here the one pose the
engine starts from is off by that much.

Each pose is compared with ground truth at the time of the newest data it
was made from (the odometry sample), as a localizer stamps the pose it
publishes and as the benchmark scores it. The same pose compared at the
moment it is read is also reported (``at_read_*``): that adds up to one
odometry period (70 ms here) of lag while driving.

With ``service=True`` the SLAM service runs around the engine as it does on
a robot: its startup localize (a robot restarting near its last saved pose)
and its periodic relocalize watchdog, on the recording's clock. Its scan
matching runs in-process and its background work inline, so the replay stays
deterministic. Without it, only the engine is exercised, which is the
like-for-like comparison with the paper's localizers.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from src import runtime
from src.config import MODE_LOCALIZING
from src.geom import conversions as conv
from src.nav.localize.global_localize import OccupancyMap
from src.nav.localize.pose_jump_gate import PoseJumpGate
from src.nav.stores.maps import MapStore
from src.slam_builtin import occupancy as occ
from src.slam_builtin import persistence
from src.slam_builtin.engine import BuiltinSlamEngine

from .lilocbench import LilocSequence
from .replay import ReplayClock, ReplaySensors, _slam_config, follow_config

# The spread the paper draws its starting particles from.
START_STD = (0.2, 0.2, math.radians(10.0))


@dataclass
class TrackingRun:
    start: conv.Pose2D
    stamps: np.ndarray  # when the data each pose was made from was taken
    est: np.ndarray  # (N, 3) published pose, map frame
    truth: np.ndarray  # (N, 3) ground truth at ``stamps``, map frame
    truth_at_read: np.ndarray  # (N, 3) ground truth when the pose was read
    wall_s: float
    # With the service: each pose it set, as (stamp, before, after).
    service_moves: List[tuple] = field(default_factory=list)
    service_log: List[str] = field(default_factory=list)
    # The SLAM service's lost filter at the end of the run, when it was on.
    lost_filter: Optional[dict] = None

    @staticmethod
    def _errors(est: np.ndarray, truth: np.ndarray):
        pos = np.hypot(est[:, 0] - truth[:, 0], est[:, 1] - truth[:, 1])
        dyaw = est[:, 2] - truth[:, 2]
        yaw = np.abs(np.degrees(np.arctan2(np.sin(dyaw), np.cos(dyaw))))
        return pos, yaw

    def errors(self):
        return self._errors(self.est, self.truth)

    def summary(self) -> Dict[str, float]:
        """The paper's Table III columns, in its units (cm, degrees, percent)."""
        pos, yaw = self.errors()
        late, late_yaw = self._errors(self.est, self.truth_at_read)
        return {
            "at_read_rmse_cm": float(100.0 * np.sqrt(np.mean(late**2))),
            "at_read_max_cm": float(100.0 * late.max()),
            "at_read_heading_rmse_deg": float(np.sqrt(np.mean(late_yaw**2))),
            "service_moves": len(self.service_moves),
            "samples": int(pos.size),
            "rmse_cm": float(100.0 * np.sqrt(np.mean(pos**2))),
            "max_cm": float(100.0 * pos.max()),
            "under_5cm_pct": float(100.0 * np.mean(pos < 0.05)),
            "under_10cm_pct": float(100.0 * np.mean(pos < 0.10)),
            "heading_rmse_deg": float(np.sqrt(np.mean(yaw**2))),
            "heading_max_deg": float(yaw.max()),
            "under_2deg_pct": float(100.0 * np.mean(yaw < 2.0)),
            "under_4deg_pct": float(100.0 * np.mean(yaw < 4.0)),
            "wall_s": round(self.wall_s, 1),
        }


def _span(seq: LilocSequence) -> tuple:
    """First and last stamp with both a scan and ground truth."""
    scan_stamps = seq.scan_stamps()
    t0 = max(float(scan_stamps[0]), float(seq.gt_stamps[0]))
    t1 = min(float(scan_stamps[-1]), float(seq.gt_stamps[-1]))
    # Ground truth interpolates between two poses, so not at its very first.
    while seq.gt_pose(t0) is None and t0 < t1:
        t0 += 0.01
    return t0, t1


def write_map(ref: OccupancyMap, folder: Path) -> None:
    """Save the reference map where the engine loads a map from."""
    grid = occ.from_occupancy_int16(
        np.asarray(ref.grid, dtype=np.int16),
        resolution=float(ref.resolution),
        origin_x=float(ref.origin_x),
        origin_y=float(ref.origin_y),
    )
    persistence.save_occupancy(Path(folder), grid)


class _InlineExecutor(concurrent.futures.ThreadPoolExecutor):
    """Runs each job at once on the caller's thread.

    The service hands its scan matching to a thread. Run there, it would
    finish at a different point of the recording on every replay.
    """

    def submit(self, fn, /, *args, **kwargs):
        done: concurrent.futures.Future = concurrent.futures.Future()
        try:
            done.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - handed to the awaiting task
            done.set_exception(exc)
        return done


class _Recorder:
    """Stands in for a module logger and keeps what was said."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def _keep(self, msg, *args, **_kw) -> None:
        try:
            self.lines.append(str(msg) % args if args else str(msg))
        except (TypeError, ValueError):
            self.lines.append(str(msg))

    info = warning = debug = error = exception = _keep


def _settle(loop: asyncio.AbstractEventLoop) -> None:
    """Run the service's tasks until all are waiting on the recording's clock."""
    while True:
        loop.run_until_complete(asyncio.sleep(0))
        if not loop._ready:  # noqa: SLF001
            return


class _Service:
    """The SLAM service around a replayed engine, ticking on the replay clock."""

    def __init__(self, engine, cfg, store, sensors) -> None:
        from src.models import slam as slam_module
        from src.nav.localize.localize_worker import LocalizeWorker
        from src.slam_builtin import localize_supervisor
        from src.slam_builtin.host import BuiltinSlamHost

        self.log = _Recorder()
        self._patched = [
            (module, module.LOGGER) for module in (slam_module, localize_supervisor)
        ]
        for module, _old in self._patched:
            module.LOGGER = self.log
        svc = slam_module.SlamService("slam")
        svc._cfg = cfg  # noqa: SLF001
        # As the robot's reconfigure builds it from the settings.
        svc._pose_jump_gate = PoseJumpGate.for_config(cfg)  # noqa: SLF001
        svc._map_store = store  # noqa: SLF001
        svc._engine = engine  # noqa: SLF001
        host = BuiltinSlamHost(engine)
        # The replay ticks the engine itself; its threads never start.
        host.slam_running = lambda: True
        svc._manager = host  # noqa: SLF001
        svc._localizer = LocalizeWorker(enabled=False)  # noqa: SLF001
        engine.set_match_outcome_hook(svc._on_tick_match_outcome)  # noqa: SLF001

        async def read_scan(bands):
            scan = sensors.get_scan(2.0)
            if scan is None or not conv.scan_has_returns(scan):
                raise RuntimeError("no lidar returns available for global_localize")
            return scan, ([np.empty((0, 2)) for _ in bands] if bands else [])

        svc._read_merged_scan_and_bands = read_scan  # noqa: SLF001
        self.svc = svc
        self.loop = asyncio.new_event_loop()
        self.loop.set_default_executor(_InlineExecutor(max_workers=1))

    def start(self) -> None:
        """Load the map and restored pose, then start the robot's checks."""
        svc = self.svc
        svc._start_mode(MODE_LOCALIZING)  # noqa: SLF001
        svc._schedule_startup_global_localize(self.loop)  # noqa: SLF001
        svc._schedule_periodic_relocalize(self.loop)  # noqa: SLF001
        _settle(self.loop)

    def step(self) -> None:
        _settle(self.loop)

    def close(self) -> None:
        svc = self.svc
        svc._cancel_periodic_relocalize_task()  # noqa: SLF001
        svc._cancel_startup_global_localize_task()  # noqa: SLF001
        try:
            _settle(self.loop)
        finally:
            self.loop.close()
            for module, old in self._patched:
                module.LOGGER = old


class CameraCheck:
    """Whether the camera backs a place, ranked the way the runtime ranks keyframes.

    The keyframes are the mapping run's camera frames the runtime would keep
    (0.75 m or 25 degrees apart). For each camera frame of the last
    ``WINDOW_S``, the runtime's place ranking (VLAD shortlist, reordered by
    matched patches) names its ``TOP`` keyframes; each is carried forward
    along odometry to now. A place is backed by the frames that name a
    keyframe within ``NEAR_M`` of it. The camera vetoes a place when another
    place is backed by ``MARGIN`` more of the frames: rooms that look alike
    to a lidar seldom look alike to a camera.

    The keyframes' poses are the mapping run's ground truth here, where a
    robot has its own map's poses; at a ``NEAR_M`` test the difference is
    small.
    """

    WINDOW_S = 10.0
    NEAR_M = 2.0
    TOP = 3
    MARGIN = 0.2
    METHOD = "shipped+patches"

    def __init__(self, seq: LilocSequence, mapping: LilocSequence, cache: Path) -> None:
        from .features import ensure_features
        from .place_eval import select_keyframes

        self.map_feats = ensure_features(mapping, cache)
        self.keyframes = select_keyframes(mapping.poses)
        self.kf_poses = [mapping.poses[k] for k in self.keyframes]
        self.feats = ensure_features(seq, cache)
        self.stamps = np.asarray(seq.stamps, dtype=float)
        self.odom_t, self.odom_pose, _twist = seq.odometry()
        self._named: Dict[int, np.ndarray] = {}

    def _odom(self, stamp: float) -> conv.Pose2D:
        i = max(0, int(np.searchsorted(self.odom_t, stamp, side="right")) - 1)
        return conv.Pose2D(*map(float, self.odom_pose[i]))

    def _named_keyframes(self, frames: List[int]) -> None:
        from .place_eval import rank_named

        todo = [f for f in frames if f not in self._named]
        if not todo:
            return
        ranking = rank_named(
            self.METHOD, self.map_feats, self.keyframes, self.feats, todo, top=self.TOP
        )
        for n, f in enumerate(todo):
            self._named[f] = ranking.order[n]

    def backing(self, pose: conv.Pose2D, stamp: float) -> Optional[tuple]:
        """(share of frames backing ``pose``, share backing the best place, frames)."""
        frames = [
            int(i)
            for i in np.nonzero(
                (self.stamps <= stamp) & (self.stamps > stamp - self.WINDOW_S)
            )[0]
        ]
        if not frames:
            return None
        self._named_keyframes(frames)
        now = self._odom(stamp)
        named = []  # (frame, keyframe pose carried forward to ``stamp``)
        for f in frames:
            moved = conv.compose_poses(
                conv.invert_pose(self._odom(float(self.stamps[f]))), now
            )
            for k in self._named[f]:
                named.append((f, conv.compose_poses(self.kf_poses[int(k)], moved)))
        frame_of = np.array([f for f, _p in named])
        pts = np.array([[p.x, p.y] for _f, p in named])

        def near(x: float, y: float) -> np.ndarray:
            return np.hypot(pts[:, 0] - x, pts[:, 1] - y) < self.NEAR_M

        def backed(x: float, y: float) -> int:
            return len(set(frame_of[near(x, y)].tolist()))

        counts = [backed(p.x, p.y) for _f, p in named]
        top = int(np.argmax(counts))
        best_poses = [
            named[i][1] for i in np.nonzero(near(*pts[top]))[0]
        ]  # the views that name the best place
        return (
            backed(pose.x, pose.y) / len(frames),
            counts[top] / len(frames),
            len(frames),
            best_poses,
        )

    def judge(self, pose: conv.Pose2D, stamp: float) -> tuple:
        """``(why the camera rejects pose, or None; poses of the place it backs)``."""
        got = self.backing(pose, stamp)
        if got is None:
            return None, []
        mine, best, frames, best_poses = got
        if mine >= best - self.MARGIN:
            return None, best_poses
        return (
            f"camera backs another place ({100 * best:.0f}% of {frames} frames "
            f"against {100 * mine:.0f}%)",
            best_poses,
        )


def track(
    seq: LilocSequence,
    ref: OccupancyMap,
    start: Optional[conv.Pose2D] = None,
    *,
    tick_hz: float = 15.0,
    max_seconds: Optional[float] = None,
    config: Optional[dict] = None,
    service: bool = False,
    start_offset_s: float = 0.0,
    global_start: bool = False,
    lost_filter: bool = False,
    camera: Optional[CameraCheck] = None,
    driving: bool = False,
) -> TrackingRun:
    """Localize through ``seq`` in ``ref`` from ``start`` (default: the true first pose).

    With ``service`` the robot's SLAM service runs around the engine, and
    ``start`` is the pose it restarts from (its saved last pose). ``driving``
    has a navigation goal in flight from ``DRIVING_AFTER_S`` in, as on a
    robot sent somewhere once localized; its commanded speed is the
    recording's, so a stop reads as a stop. ``camera``
    lets the lost filter ask the camera before it moves the tracker.
    """
    t_wall = time.perf_counter()
    t0, t1 = _span(seq)
    if start_offset_s:
        t0 = max(t0, float(seq.gt_stamps[0]) + float(start_offset_s))
        while seq.gt_pose(t0) is None and t0 < t1:
            t0 += 0.01
    if max_seconds is not None:
        t1 = min(t1, t0 + float(max_seconds))
    first = seq.gt_pose(t0)
    if first is None:
        raise ValueError(f"{seq.name}: no ground truth at the first scan")
    start = first if start is None else start
    clock = ReplayClock(t0)
    rows = []
    moves: List[tuple] = []
    driver: Optional[_Service] = None
    with tempfile.TemporaryDirectory(prefix="nav-track-") as tmp, clock:
        if lost_filter and not service:
            raise ValueError(
                "the lost filter runs in the SLAM service; use service=True"
            )
        cfg = _slam_config(
            Path(tmp),
            vision=False,
            extra={
                "mode": MODE_LOCALIZING,
                "lost_filter": bool(lost_filter),
                **(config or {}),
            },
        )
        follow_config(seq, cfg)
        store = MapStore(tmp)
        handle = store.get_or_create_map("reference")
        store.set_active_map("reference")
        write_map(ref, handle.root)
        sensors = ReplaySensors(seq, clock)
        engine = BuiltinSlamEngine(
            cfg,
            sensors,
            store,
            logger=lambda _msg: None,
            rate_hz=tick_hz,  # type: ignore[arg-type]
        )
        # A replay is the same every time: the wall field is built in line.
        engine._FINE_FIELD_INLINE = True
        if service:
            # A robot restarting: its last pose is saved with the map, unless
            # it has to find itself from nothing.
            if not global_start:
                persistence.save_last_pose(handle.root, start)
            driver = _Service(engine, cfg, store, sensors)
            if camera is not None:
                # The service asks on its own clock; the camera check knows
                # the recording's.
                driver.svc._lost_filter_camera = (  # noqa: SLF001
                    lambda pose, now: camera.judge(pose, clock.stamp(now))
                )
            real_set_pose = engine.set_pose

            def set_pose(pose: conv.Pose2D) -> None:
                before = engine.get_pose()
                real_set_pose(pose)
                moves.append((clock.stamp(clock.now), before, pose))

            engine.set_pose = set_pose
            driver.start()
        else:
            engine.configure_mode(MODE_LOCALIZING, handle.root)
            if not global_start:
                engine.set_pose(start)
        period = 1.0 / float(tick_hz)
        stamp = t0
        nav = (
            _ReplayNavigation(sensors, clock, t0 + DRIVING_AFTER_S) if driving else None
        )
        if nav is not None:
            runtime.register_nav_host(_REPLAY_NAV, nav)
        while stamp <= t1:
            clock.now = clock.of(stamp)
            engine._tick()  # noqa: SLF001
            if driver is not None:
                driver.step()
            taken = sensors.odom_taken
            truth = seq.gt_pose(taken) if math.isfinite(taken) else None
            now = seq.gt_pose(stamp)
            if truth is not None and now is not None:
                pose = engine.get_pose()
                rows.append(
                    (
                        taken,
                        (pose.x, pose.y, pose.theta),
                        (truth.x, truth.y, truth.theta),
                        (now.x, now.y, now.theta),
                    )
                )
            stamp += period
        lost = None
        if driver is not None:
            filt = driver.svc._lost_filter  # noqa: SLF001
            lost = filt.status() if filt is not None else None
            driver.close()
        if nav is not None:
            runtime.unregister_nav_host(_REPLAY_NAV)
    return TrackingRun(
        start=start,
        stamps=np.array([r[0] for r in rows]),
        est=np.array([r[1] for r in rows]),
        truth=np.array([r[2] for r in rows]),
        truth_at_read=np.array([r[3] for r in rows]),
        wall_s=time.perf_counter() - t_wall,
        service_moves=moves,
        service_log=(list(driver.log.lines) if driver is not None else []),
        lost_filter=lost,
    )


DRIVING_AFTER_S = 10.0
_REPLAY_NAV = "replay-navigation"


class _ReplayNavigation:
    """A navigation host with a goal in flight, driving at the recording's speed."""

    def __init__(self, sensors, clock, from_stamp: float) -> None:
        self._sensors, self._clock, self._from = sensors, clock, float(from_stamp)

    def nav_status(self) -> dict:
        if self._clock.stamp(self._clock.now) < self._from:
            return {"active": False}
        odom = self._sensors.get_odom()
        vx = float(odom.vx) if odom is not None else 0.0
        vy = float(odom.vy) if odom is not None else 0.0
        w = float(odom.vtheta) if odom is not None else 0.0
        return {
            "active": True,
            "cmd_vx_mps": vx,
            "cmd_vy_mps": vy,
            "cmd_vtheta_rad_s": w,
            "number_of_recoveries": 0,
        }


def perturbed_starts(
    first: conv.Pose2D, count: int, *, seed: int = 0
) -> List[conv.Pose2D]:
    """``count`` starting poses around ``first``, drawn with ``START_STD``."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(count)):
        dx, dy, dth = rng.normal(0.0, START_STD)
        out.append(
            conv.Pose2D(
                first.x + dx, first.y + dy, conv.normalize_angle(first.theta + dth)
            )
        )
    return out


def _mean_std(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = [k for k in rows[0] if k != "samples"]
    return {
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "std": {k: float(np.std([r[k] for r in rows])) for k in keys},
    }


def evaluate_tracking(
    seq: LilocSequence,
    ref: OccupancyMap,
    *,
    starts: int = 10,
    seed: int = 0,
    max_seconds: Optional[float] = None,
    service: bool = False,
    localizer: Optional[str] = None,
    lost_filter: bool = False,
    config: Optional[dict] = None,
    driving: bool = False,
    log=print,
) -> dict:
    """One run from the true first pose, then ``starts`` from drawn poses.

    ``localizer``: ``engine``, ``service`` (same as ``service=True``),
    ``emcl2`` (the particle filter in ``emcl``, seeded per start) or ``amcl``
    (``amcl.Amcl`` on its defaults, untuned: 14.7 cm on LILocBench's static run
    where the paper's AMCL gets 3.1). ``config``
    adds SLAM settings for the engine and the service.
    """
    who = localizer or ("service" if service else "engine")

    def run_from(start, i):
        if who == "emcl2":
            return track_emcl(seq, ref, start, seed=i, max_seconds=max_seconds)
        if who == "amcl":
            return track_amcl(seq, ref, start, seed=i, max_seconds=max_seconds)
        return track(
            seq,
            ref,
            start,
            max_seconds=max_seconds,
            service=who == "service",
            # The lost filter is part of the SLAM service.
            lost_filter=lost_filter and who == "service",
            config=config,
            driving=driving,
        )

    first = seq.gt_pose(_span(seq)[0])
    exact = run_from(first, 0)
    lidars = list(getattr(seq, "lidars", ()))
    out: dict = {"lidars": lidars, "true_start": exact.summary()}
    log(
        f"  {seq.name} [{'+'.join(lidars)}, {who}]: true start "
        f"{out['true_start']['rmse_cm']:.2f} cm rmse in {exact.wall_s:.0f} s"
    )
    if starts > 0:
        runs = []
        for i, start in enumerate(perturbed_starts(first, starts, seed=seed)):
            run = run_from(start, i + 1)
            summary = run.summary()
            summary["start_offset_m"] = float(
                math.hypot(start.x - first.x, start.y - first.y)
            )
            summary["start_offset_deg"] = float(
                abs(math.degrees(conv.normalize_angle(start.theta - first.theta)))
            )
            runs.append(summary)
            log(
                f"  {seq.name} [{'+'.join(lidars)}, {who}]: start {i + 1}/{starts} "
                f"({summary['start_offset_m']:.2f} m, {summary['start_offset_deg']:.0f} deg off) "
                f"{summary['rmse_cm']:.2f} cm rmse"
            )
        out["drawn_starts"] = {"runs": runs, **_mean_std(runs)}
    return out


def track_emcl(
    seq: LilocSequence,
    ref: OccupancyMap,
    start: Optional[conv.Pose2D] = None,
    *,
    refine: bool = False,
    seed: int = 0,
    tick_hz: float = 15.0,
    max_seconds: Optional[float] = None,
    params=None,
) -> TrackingRun:
    """Localize with the expansion-resetting particle filter (``emcl.Emcl``).

    Particles start spread around ``start`` as the paper spreads them around
    the true pose. With ``refine`` the stack's scan matcher refines the
    filter's estimate against the map after every scan, and that refined
    pose is what is published (the filter itself is not told).
    """
    from src.slam_builtin import scan_match

    from .emcl import Emcl

    t_wall = time.perf_counter()
    t0, t1 = _span(seq)
    if max_seconds is not None:
        t1 = min(t1, t0 + float(max_seconds))
    first = seq.gt_pose(t0)
    start = first if start is None else start
    odom_t, odom_pose, _twist = seq.odometry()
    pf = Emcl(ref, start, START_STD, params=params, seed=seed)
    lookup = scan_match.occupied_lookup(ref) if refine else None
    correction = conv.Pose2D(0.0, 0.0, 0.0)
    last_taken = float("nan")
    rows = []
    period = 1.0 / float(tick_hz)
    stamp = t0
    while stamp <= t1:
        i = int(np.searchsorted(odom_t, stamp, side="right")) - 1
        if i >= 0:
            x, y, yaw = odom_pose[i]
            pf.move(conv.Pose2D(float(x), float(y), float(yaw)))
            scan, taken = seq.scan_before(stamp)
            if scan is not None and taken != last_taken:
                last_taken = taken
                pf.weigh(scan)
                if refine:
                    est = pf.estimate()
                    found = scan_match.refine_pose(
                        ref, scan, est, occupied_lookup=lookup
                    )
                    correction = (
                        conv.compose_poses(found[0], conv.invert_pose(est))
                        if found[0] is not None
                        else conv.Pose2D(0.0, 0.0, 0.0)
                    )
            pose = conv.compose_poses(correction, pf.estimate())
            taken_odom = float(odom_t[i])
            truth = seq.gt_pose(taken_odom)
            now = seq.gt_pose(stamp)
            if truth is not None and now is not None:
                rows.append(
                    (
                        taken_odom,
                        (pose.x, pose.y, pose.theta),
                        (truth.x, truth.y, truth.theta),
                        (now.x, now.y, now.theta),
                    )
                )
        stamp += period
    return TrackingRun(
        start=start,
        stamps=np.array([r[0] for r in rows]),
        est=np.array([r[1] for r in rows]),
        truth=np.array([r[2] for r in rows]),
        truth_at_read=np.array([r[3] for r in rows]),
        wall_s=time.perf_counter() - t_wall,
        service_log=[f"expansion resets: {pf.resets}"],
    )


_AMCL_FIELDS: Dict[int, np.ndarray] = {}


def track_amcl(
    seq: LilocSequence,
    ref: OccupancyMap,
    start: Optional[conv.Pose2D] = None,
    *,
    seed: int = 0,
    tick_hz: float = 15.0,
    max_seconds: Optional[float] = None,
    params=None,
) -> TrackingRun:
    """Localize with adaptive Monte Carlo localization (``amcl.Amcl``).

    Particles start spread around ``start`` as the paper spreads them around
    the true pose. The published pose is the filter's last estimate carried
    forward by odometry, as AMCL publishes it.
    """
    from .amcl import Amcl, AmclParams, distance_field

    t_wall = time.perf_counter()
    t0, t1 = _span(seq)
    if max_seconds is not None:
        t1 = min(t1, t0 + float(max_seconds))
    first = seq.gt_pose(t0)
    start = first if start is None else start
    p = params or AmclParams()
    key = id(ref)
    if key not in _AMCL_FIELDS:
        _AMCL_FIELDS[key] = distance_field(ref, p.max_dist)
    pf = Amcl(ref, start, START_STD, params=p, seed=seed, field=_AMCL_FIELDS[key])
    odom_t, odom_pose, _twist = seq.odometry()
    rows = []
    period = 1.0 / float(tick_hz)
    stamp = t0
    while stamp <= t1:
        i = int(np.searchsorted(odom_t, stamp, side="right")) - 1
        if i >= 0:
            x, y, yaw = odom_pose[i]
            if pf.odometry(conv.Pose2D(float(x), float(y), float(yaw))):
                scan, _taken = seq.scan_before(stamp)
                if scan is not None:
                    pf.update(scan)
            pose = pf.estimate()
            taken_odom = float(odom_t[i])
            truth = seq.gt_pose(taken_odom)
            now = seq.gt_pose(stamp)
            if truth is not None and now is not None:
                rows.append(
                    (
                        taken_odom,
                        (pose.x, pose.y, pose.theta),
                        (truth.x, truth.y, truth.theta),
                        (now.x, now.y, now.theta),
                    )
                )
        stamp += period
    return TrackingRun(
        start=start,
        stamps=np.array([r[0] for r in rows]),
        est=np.array([r[1] for r in rows]),
        truth=np.array([r[2] for r in rows]),
        truth_at_read=np.array([r[3] for r in rows]),
        wall_s=time.perf_counter() - t_wall,
        service_log=[f"filter updates: {pf.updates}"],
    )
