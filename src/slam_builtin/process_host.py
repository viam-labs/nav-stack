"""SLAM's engine in its own process.

SLAM's matching, painting, loop closure and repairs are heavy NumPy work.
Run in the module's process, they held Python's interpreter lock against
navigation's control loop, the module's event loop (base commands, the Viam
API) and everything else there. Here the engine runs in a child process, and
the module talks to it through ``RemoteEngine``, which stands in for
``BuiltinSlamEngine``:

- The module keeps the Viam connection and reads the lidars and odometry as
  before. Odometry readings go to the child as they are taken. A scan goes
  when the engine's turn asks for one: the child asks, the module answers
  with its newest scan (or that nothing is new), as the engine's fresh read
  did in the module's process. No scan crosses that the engine will not
  look at. The engine reads all of it through ``FedSensors``.
- The child sends back its pose whenever it moves, with when the odometry
  reading it goes with was taken (``pose_anchor``). The module adds its own
  odometry since then, so navigation's pose reads never wait on the child.
- The map comes back when the engine's map generation changes, or once it
  is a second old.
- Every other engine call is forwarded, and the engine's hooks come back as
  events.

If the child dies, it is started again on the same map and mode, as a module
restart would; meanwhile navigation's pose stops moving on with odometry once
it is three seconds old, and navigation slows and stops on a stale pose.

The child is ``slam_child``, started as a plain subprocess with one end of a
socket. It imports the engine and not this module's Viam side. If this
process dies, the child reads the end of the socket and exits.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import os
import pickle
import queue
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ..geom import conversions as conv
from .odom_samples import sample_at as _sample_at

# How often the module sends new odometry readings to the child.
FEED_HZ = 50.0
# How often the child checks whether its pose moved.
ANCHOR_POLL_S = 0.01
# A map older than this is fetched again even with the same generation
# (the generation only moves every 20 paints).
MAP_MAX_AGE_S = 1.0
# Odometry readings the module keeps for the pose now and in the recent past.
ODOM_HISTORY = 400
START_TIMEOUT_S = 120.0
STOP_TIMEOUT_S = 30.0

# Engine calls the module makes that go to the child as they are.
FORWARDED = frozenset(
    {
        "add_obstacles",
        "apply_map_pose_correction",
        "awaiting_seed",
        "clear_obstacles",
        "clear_region",
        "diagnostics",
        "get_odom_twist",
        "hold_paint_while_pose_in_doubt",
        "latest_scan",
        "mapping_revisit_interval_s",
        "note_paint_discs",
        "odometry_chain",
        "optimize_pose_graph",
        "paint_hold",
        "pose_reach_m",
        "pose_restored_from_disk",
        "refresh_map_health",
        "repair_status",
        "reset_map",
        "run_loop_closure",
        "save_map",
        "set_pose",
        "start_repair",
        "undo_repair",
        "vision_anchor",
    }
)
# Calls handled by the child's server itself, besides the engine's.
SERVER_CALLS = frozenset(
    {"configure_mode", "start", "stop", "get_map", "pose_anchor", "_localization_map"}
)
_HOOKS = ("match_outcome", "keyframe", "anchor_motion")


class SlamProcessError(RuntimeError):
    """SLAM's process is not running, or died during the call."""


def _child_config(cfg):
    """The SLAM config without what cannot cross to another process.

    Lidar ``self_filter`` is a bound method of the module's robot-body
    tracker. The engine does not use it (or the lidar mounts): scans arrive
    already filtered and in the base frame.
    """
    lidars = [
        dataclasses.replace(lidar, self_filter=None)
        if getattr(lidar, "self_filter", None) is not None
        else lidar
        for lidar in cfg.lidars
    ]
    return dataclasses.replace(cfg, lidars=lidars)


def portable(exc: BaseException) -> BaseException:
    """``exc`` if it survives pickling, else a ``RuntimeError`` naming it."""
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:  # noqa: BLE001
        return RuntimeError(f"{type(exc).__name__}: {exc}")


# A 3D lidar's scan carries its points twice: ``cloud_xyz``, and ``cloud_xy``
# with the same x and y. Only the first crosses; this stands in for the second.
_XY_IN_XYZ = "xy-in-xyz"


def _lean_scan(scan, memo: dict):
    """``scan`` to send: without ``cloud_xy`` when ``cloud_xyz`` holds the same x and y.

    That is 16 of a point's 40 bytes. ``memo`` keeps one lean copy per scan,
    so a scan sent as both the merged scan and a lidar's own stays one object.
    """
    key = id(scan)
    if key in memo:
        return memo[key]
    lean = scan
    xy = getattr(scan, "cloud_xy", None)
    xyz = getattr(scan, "cloud_xyz", None)
    if (
        isinstance(xy, np.ndarray)
        and isinstance(xyz, np.ndarray)
        and xyz.ndim == 2
        and xyz.shape[1] >= 3
        and xy.shape == (xyz.shape[0], 2)
        and np.array_equal(xy, xyz[:, :2])
    ):
        lean = dataclasses.replace(scan, cloud_xy=_XY_IN_XYZ)
    memo[key] = lean
    return lean


def restore_scans(msg: dict) -> None:
    """Give the scans in ``msg`` back the ``cloud_xy`` that ``_lean_scan`` left out."""
    scans = [msg.get("scan")] + [scan for _name, scan in msg.get("frames") or ()]
    for scan in scans:
        if scan is not None and isinstance(getattr(scan, "cloud_xy", None), str):
            scan.cloud_xy = np.ascontiguousarray(scan.cloud_xyz[:, :2], dtype=float)


# -- the module's side ----------------------------------------------------------


class RemoteEngine:
    """``BuiltinSlamEngine``'s surface, with the engine running in its own process."""

    def __init__(
        self,
        cfg,
        sensors,
        map_store,
        *,
        logger: Optional[Callable[[str], None]] = None,
        rate_hz: float = 10.0,
        match_period_s: float = 0.3,
    ) -> None:
        from .engine import BuiltinSlamEngine

        self._cfg = cfg
        self._sensors = sensors
        self._logger = logger
        self._init = {
            "cfg": _child_config(cfg),
            "maps_dir": str(map_store.maps_dir),
            "rate_hz": float(rate_hz),
            "match_period_s": float(match_period_s),
        }

        # The engine's turn: odometry is read at least this often, as the
        # engine read it in this process (``_odom_due``).
        self._turn_s = 1.0 / max(float(rate_hz), 1.0)
        self._lock = threading.Lock()
        self._track = PoseTrack(
            ahead_max_s=BuiltinSlamEngine._POSE_AHEAD_MAX_S,
            ahead_m_s=BuiltinSlamEngine._POSE_AHEAD_M_S,
            ahead_rad_s=BuiltinSlamEngine._POSE_AHEAD_RAD_S,
        )
        self._map: Optional[dict] = None
        self._map_key: Optional[tuple] = None
        self._loc_map: Optional[tuple] = None
        self._hooks: Dict[str, Optional[Callable]] = {name: None for name in _HOOKS}
        self._mode: Optional[tuple] = None
        self._running = False
        self._closed = threading.Event()
        self.restarts = 0

        self._ids = itertools.count(1)
        self._pending: Dict[int, Future] = {}
        self._send_lock = threading.Lock()
        self._conn = None
        self._proc = None
        self._ready = threading.Event()
        self._restarting = threading.Lock()
        # Restarts are for a child that ran: one that cannot start at all
        # fails the constructor.
        self._started = False
        self._events: "queue.Queue" = queue.Queue()
        # The child's requests for a scan, and the scan it was last sent.
        self._scan_wanted: "queue.Queue" = queue.Queue()
        self._last_scan = None
        self._spawn()
        self._started = True
        threading.Thread(target=self._dispatch, name="slam-events", daemon=True).start()
        self._feeder = threading.Thread(
            target=self._feed, name="slam-feed", daemon=True
        )
        self._feeder.start()

    # -- process ---------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self._logger is not None:
            try:
                self._logger(msg)
            except Exception:  # noqa: BLE001
                pass

    def _spawn(self) -> None:
        # A socket pair, one end inherited by the child: what a duplex
        # ``multiprocessing.Pipe`` is, without ``spawn`` loading this whole
        # module again in the child.
        ours_sock, theirs_sock = socket.socketpair()
        ours = Connection(ours_sock.detach())
        theirs_fd = theirs_sock.detach()
        package = __package__ or "src.slam_builtin"
        # The child keeps this process's working folder, so a relative path
        # means the same in both; ``PYTHONPATH`` lets ``-m`` find the package.
        root = Path(__file__).resolve().parents[package.count(".") + 1]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", f"{package}.slam_child", str(theirs_fd)],
                pass_fds=(theirs_fd,),
                env=env,
            )
        except Exception:
            ours.close()
            raise
        finally:
            os.close(theirs_fd)
        # The settings go first, before any other thread can reach the
        # connection: the child takes its first message for them. (The thread
        # that sends odometry once got in ahead, and the child exited.)
        try:
            ours.send(("init", self._init))
        except (OSError, ValueError) as exc:
            proc.kill()
            ours.close()
            raise SlamProcessError(f"SLAM process did not start ({exc})") from exc
        self._ready.clear()
        # A new child has no scan yet: the next answer sends one.
        self._last_scan = None
        self._conn, self._proc = ours, proc
        threading.Thread(
            target=self._read, args=(ours, proc), name="slam-reader", daemon=True
        ).start()
        deadline = time.monotonic() + START_TIMEOUT_S
        while not self._ready.wait(0.1):
            if proc.poll() is not None:
                raise SlamProcessError(
                    f"SLAM process exited while starting (code {proc.returncode})"
                )
            if time.monotonic() > deadline:
                proc.kill()
                raise SlamProcessError("SLAM process did not start")
        for name, fn in self._hooks.items():
            if fn is not None:
                self._send(("hook", name, True))

    def _send(self, msg) -> None:
        conn = self._conn
        if conn is None:
            raise SlamProcessError("SLAM process is not running")
        with self._send_lock:
            try:
                conn.send(msg)
            except (OSError, ValueError, BrokenPipeError) as exc:
                raise SlamProcessError(f"SLAM process is not running ({exc})") from exc

    def _read(self, conn, proc) -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            except Exception as exc:  # noqa: BLE001 - a message that would not load
                self._log(f"SLAM process: unreadable message ({exc})")
                continue
            kind = msg[0]
            if kind == "anchor":
                self._track.set_anchor(msg[1])
                recorder = getattr(self._sensors, "recorder", None)
                if recorder is not None:
                    recorder.pose(time.monotonic(), msg[1])
            elif kind == "ret":
                _, cid, ok, value = msg
                fut = self._pending.pop(cid, None)
                if fut is not None:
                    if ok:
                        fut.set_result(value)
                    else:
                        fut.set_exception(value)
            elif kind == "want_scan":
                self._scan_wanted.put((msg[1], msg[2]))
            elif kind == "event":
                self._events.put((msg[1], msg[2]))
            elif kind == "log":
                self._log(msg[1])
            elif kind == "ready":
                self._ready.set()
        if conn is not self._conn:
            return
        # The child is gone: fail the calls waiting on it, then start it again.
        self._conn = None
        pending, self._pending = self._pending, {}
        for fut in pending.values():
            fut.set_exception(SlamProcessError("SLAM process exited during the call"))
        if self._closed.is_set() or not self._started:
            return
        code = None
        if proc is not None:
            try:
                code = proc.wait(5.0)
            except subprocess.TimeoutExpired:
                pass
        self._log(f"SLAM process exited (code {code}); starting it again")
        threading.Thread(target=self._restart, name="slam-restart", daemon=True).start()

    def _restart(self) -> None:
        """Start the child again on the same map and mode. One restart at a time."""
        if not self._restarting.acquire(blocking=False):
            return  # the restart under way sees this child gone too, and retries
        try:
            delay = 1.0
            while not self._closed.is_set():
                try:
                    self._spawn()
                    self.restarts += 1
                    if self._mode is not None:
                        self._call("configure_mode", *self._mode)
                    if self._running:
                        self._call("start")
                    self._refresh_anchor()
                    self._log("SLAM process running again")
                    break
                except Exception as exc:  # noqa: BLE001 - keep trying
                    self._log(f"SLAM process restart failed: {exc}")
                    time.sleep(delay)
                    delay = min(delay * 2.0, 30.0)
        finally:
            self._restarting.release()
        # A child that died just as this finished found a restart under way
        # and left it to this one.
        if self._conn is None and not self._closed.is_set():
            self._restart()

    def _dispatch(self) -> None:
        while True:
            name, args = self._events.get()
            fn = self._hooks.get(name)
            if fn is None:
                continue
            try:
                fn(*args)
            except Exception:  # noqa: BLE001 - as the engine does for its hooks
                self._log(f"SLAM {name} hook failed: {traceback.format_exc(limit=3)}")

    def _call(self, name: str, *args, **kwargs):
        fut: Future = Future()
        cid = next(self._ids)
        self._pending[cid] = fut
        try:
            self._send(("call", cid, name, args, kwargs))
        except SlamProcessError:
            self._pending.pop(cid, None)
            raise
        return fut.result()

    def __getattr__(self, name: str):
        if name in FORWARDED:
            return functools.partial(self._call, name)
        raise AttributeError(name)

    def diagnostics(self) -> dict:
        out = self._call("diagnostics")
        out.setdefault("slam_process", {})["restarts"] = self.restarts
        return out

    # -- what the module sends ---------------------------------------------------
    def _odom_label(self) -> float:
        fn = getattr(self._sensors, "odom_taken_at", None)
        if callable(fn):
            try:
                at = fn()
            except Exception:  # noqa: BLE001
                at = None
            if at is not None:
                return float(at)
        return time.monotonic()

    def _scan_answer(self, msg: Dict[str, Any], max_age_s: float) -> str:
        """Read the newest scan as the engine would; put it in ``msg`` if it is new."""
        sensors = self._sensors
        try:
            scan = sensors.get_scan(max_age_s=max_age_s, fresh=True)
        except TypeError:  # sensors without the ``fresh`` keyword
            scan = sensors.get_scan(max_age_s=max_age_s)
        except Exception:  # noqa: BLE001
            scan = None
        if scan is None:
            return "none"
        if scan is self._last_scan:
            return "same"
        self._last_scan = scan
        now = time.monotonic()
        age = _call_float(sensors, "scan_age_s", 0.0)
        frames_fn = getattr(sensors, "mapping_frames", None)
        frames = frames_fn() if callable(frames_fn) else []
        memo: dict = {}
        captured = _call_float(sensors, "scan_captured_at", now)
        recorder = getattr(sensors, "recorder", None)
        if recorder is not None:
            recorder.used(now, captured)
        msg.update(
            scan=_lean_scan(scan, memo),
            scan_first_seen_at=now - (age if math.isfinite(age) else 0.0),
            scan_captured_at=captured,
            frames=[
                (getattr(lidar, "name", lidar), _lean_scan(s, memo))
                for lidar, s in frames
            ],
        )
        return "new"

    def _odom_due(self, now: float, last_read_at: float) -> bool:
        """Whether to read odometry now.

        As the engine did in this process: a reading per turn. And, to keep
        navigation's pose fresh, as soon as the sampler has a new one, but
        not more often. Between the sampler's readings ``get_odom`` hands out
        a stand-in (on tracer2a, the IMU's: no pose, no wheel speed), which
        the engine in this process almost never saw: reading at 50 Hz sent
        it more stand-ins than real readings.
        """
        ready_fn = getattr(self._sensors, "odom_ready", None)
        if callable(ready_fn):
            try:
                if ready_fn():
                    return True
            except Exception:  # noqa: BLE001
                pass
        return now - last_read_at >= self._turn_s

    def _feed(self) -> None:
        """Send odometry as it is read, and answer the child's requests for a scan."""
        from ..runtime import any_navigation_active

        period = 1.0 / FEED_HZ
        sensors = self._sensors
        status_at = nav_at = 0.0
        odom_read_at = -math.inf
        next_push = time.monotonic()
        while not self._closed.is_set():
            try:
                wanted = self._scan_wanted.get(
                    timeout=max(0.0, next_push - time.monotonic())
                )
            except queue.Empty:
                wanted = None
            while wanted is not None:  # only the newest request matters
                try:
                    wanted = self._scan_wanted.get_nowait()
                except queue.Empty:
                    break
            began = time.monotonic()
            if began >= next_push:
                next_push = max(next_push + period, began)
            msg: Dict[str, Any] = {}
            # A reading the sampler has goes out at once, with a scan if one
            # is wanted, so the engine pairs the scan with odometry read at
            # the same moment. A scan request alone does not read: the reading
            # for this turn may already have gone, and reading again would
            # send the stand-in instead.
            odom = None
            if self._odom_due(began, odom_read_at):
                odom_read_at = began
                try:
                    odom = sensors.get_odom()
                except Exception:  # noqa: BLE001
                    odom = None
            if odom is not None:
                at = self._odom_label()
                self._track.add_odom(at, odom)
                msg["odom"] = [(at, odom)]
            if began - status_at >= 1.0:
                status_at = began
                status_fn = getattr(sensors, "odom_status", None)
                if callable(status_fn):
                    try:
                        msg["odom_status"] = status_fn()
                    except Exception:  # noqa: BLE001
                        pass
            if began - nav_at >= 0.2:
                nav_at = began
                try:
                    msg["nav_active"] = bool(any_navigation_active())
                except Exception:  # noqa: BLE001
                    pass
            try:
                if wanted is not None:
                    seq, max_age_s = wanted
                    status = self._scan_answer(msg, float(max_age_s))
                    self._send(("scan", seq, status, msg))
                elif msg:
                    self._send(("feed", msg))
            except SlamProcessError:
                pass

    # -- lifecycle -----------------------------------------------------------------
    def configure_mode(self, mode: str, map_dir=None) -> None:
        self._mode = (mode, map_dir)
        self._call("configure_mode", mode, map_dir)
        self._refresh_anchor()

    def start(self) -> None:
        self._running = True
        self._call("start")

    def stop(self) -> None:
        self._running = False
        self._closed.set()
        proc = self._proc
        try:
            self._call("stop")
        except Exception:  # noqa: BLE001
            pass
        try:
            self._send(("exit",))
        except SlamProcessError:
            pass
        if proc is not None:
            try:
                proc.wait(STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5.0)
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def _refresh_anchor(self) -> None:
        self._track.set_anchor(self._call("pose_anchor"))

    # -- hooks -----------------------------------------------------------------------
    def _set_hook(self, name: str, hook) -> None:
        self._hooks[name] = hook
        self._send(("hook", name, hook is not None))

    def set_match_outcome_hook(self, hook) -> None:
        self._set_hook("match_outcome", hook)

    def set_keyframe_hook(self, hook) -> None:
        self._set_hook("keyframe", hook)

    def set_anchor_motion_hook(self, hook) -> None:
        self._set_hook("anchor_motion", hook)

    # -- the pose, here (``PoseTrack``) --------------------------------------
    def get_pose(self) -> conv.Pose2D:
        return self._track.get_pose()

    def get_pose_now(self) -> conv.Pose2D:
        return self._track.get_pose_now()

    def get_pose_now_at(self, t: float) -> Optional[conv.Pose2D]:
        return self._track.get_pose_now_at(t)

    def get_pose_at(self, t: float) -> Optional[conv.Pose2D]:
        return self._track.get_pose_at(t)

    def pose_now_age_s(self) -> Optional[float]:
        return self._track.pose_now_age_s()

    def pose_anchor(self):
        return self._track.anchor()

    # -- maps ---------------------------------------------------------------------------
    def get_map(self) -> Optional[dict]:
        now = time.monotonic()
        generation = self._track.anchor()[3]
        with self._lock:
            cached, key = self._map, self._map_key
        if cached is not None and key is not None:
            gen, at = key
            if gen == generation and now - at < MAP_MAX_AGE_S:
                return dict(cached)
        data = self._call("get_map")
        with self._lock:
            self._map, self._map_key = data, (generation, now)
        return None if data is None else dict(data)

    def localization_map(self):
        with self._lock:
            known = self._loc_map
        ident, occ = self._call(
            "_localization_map", None if known is None else known[0]
        )
        if occ is None and known is not None and known[0] == ident:
            return known
        with self._lock:
            self._loc_map = (ident, occ)
        return ident, occ


class PoseTrack:
    """Navigation's pose, here: SLAM's last pose plus odometry read since.

    The child sends ``(pose, odom_at, turn_done_at, generation)`` whenever
    its pose moves (``BuiltinSlamEngine.pose_anchor``); ``odom_at`` names the
    odometry reading the pose goes with. The readings themselves are kept
    here as they are sent, so the pose now, and at any time in the last few
    seconds, is worked out without asking the child, as the engine's own
    ``get_pose_now`` / ``get_pose_now_at`` / ``get_pose_at`` do.
    """

    def __init__(
        self,
        *,
        ahead_max_s: float,
        ahead_m_s: float,
        ahead_rad_s: float,
        history: int = ODOM_HISTORY,
    ) -> None:
        self._lock = threading.Lock()
        self._anchor: Tuple[conv.Pose2D, Optional[float], Optional[float], int] = (
            conv.Pose2D(0.0, 0.0, 0.0),
            None,
            None,
            0,
        )
        self._odom: deque = deque(maxlen=int(history))
        self._ahead_max_s = float(ahead_max_s)
        self._ahead_m_s = float(ahead_m_s)
        self._ahead_rad_s = float(ahead_rad_s)

    def set_anchor(self, anchor) -> None:
        with self._lock:
            self._anchor = anchor

    def anchor(self):
        with self._lock:
            return self._anchor

    def add_odom(self, at: float, reading: conv.OdomReading) -> None:
        with self._lock:
            self._odom.append((float(at), reading))

    def _motion(self, t0: float, t1: float) -> Optional[conv.Pose2D]:
        """Body-frame odometry from time ``t0`` to ``t1`` (either order)."""
        with self._lock:
            hist = list(self._odom)
        if not hist:
            return None
        lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
        if lo < hist[0][0]:
            return None
        a = _sample_at(hist, lo)[1]
        b = _sample_at(hist, min(hi, hist[-1][0]))[1]
        if a is None or b is None or a.pose is None or b.pose is None:
            return None
        motion = conv.compose_poses(conv.invert_pose(a.pose), b.pose)
        return motion if t0 <= t1 else conv.invert_pose(motion)

    def _ahead(self, t: Optional[float] = None) -> Optional[Tuple[conv.Pose2D, float]]:
        """Odometry from the pose's reading to ``t`` (else the newest): ``(motion, when)``."""
        with self._lock:
            at = self._anchor[1]
            newest = self._odom[-1][0] if self._odom else None
        if at is None or newest is None:
            return None
        when = newest if t is None else min(float(t), newest)
        span = when - at
        if not 0.0 <= span <= self._ahead_max_s:
            return None
        motion = self._motion(at, when)
        if motion is None:
            return None
        if (
            math.hypot(motion.x, motion.y) > 0.2 + self._ahead_m_s * span
            or abs(motion.theta) > 0.2 + self._ahead_rad_s * span
        ):
            return None
        return motion, when

    def get_pose(self) -> conv.Pose2D:
        """SLAM's own pose, where the robot was at its reading."""
        with self._lock:
            return self._anchor[0]

    def get_pose_now(self) -> conv.Pose2D:
        pose = self.get_pose()
        ahead = self._ahead()
        return pose if ahead is None else conv.compose_poses(pose, ahead[0])

    def get_pose_now_at(self, t: float) -> Optional[conv.Pose2D]:
        """The pose at monotonic ``t``: back from SLAM's reading, or on from it."""
        with self._lock:
            pose, at = self._anchor[0], self._anchor[1]
        if at is None or not math.isfinite(t):
            return None
        if t <= at:
            back = self._motion(t, at)
            if back is None:
                return None
            return conv.compose_poses(pose, conv.invert_pose(back))
        ahead = self._ahead(t)
        return pose if ahead is None else conv.compose_poses(pose, ahead[0])

    def get_pose_at(self, t: float) -> Optional[conv.Pose2D]:
        """SLAM's pose with the odometry since ``t`` undone (``None`` outside history)."""
        with self._lock:
            pose, at = self._anchor[0], self._anchor[1]
        if at is None or not math.isfinite(t):
            return None
        if t >= at:
            return pose
        back = self._motion(t, at)
        if back is None:
            return None
        return conv.compose_poses(pose, conv.invert_pose(back))

    def pose_now_age_s(self) -> Optional[float]:
        """Since the reading the pose now ends on, else since SLAM's last turn."""
        now = time.monotonic()
        ahead = self._ahead()
        if ahead is not None:
            return max(0.0, now - ahead[1])
        with self._lock:
            done = self._anchor[2]
        return None if done is None else max(0.0, now - done)


def _call_float(obj, name: str, default: float) -> float:
    fn = getattr(obj, name, None)
    if not callable(fn):
        return default
    try:
        return float(fn())
    except Exception:  # noqa: BLE001
        return default
