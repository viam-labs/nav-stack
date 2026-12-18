"""Record what builtin SLAM reads, to replay a drive later (``record``).

Each recording is a new folder under ``record_dir``, named for when it
started (UTC), with:

- ``meta.json``: the format, when the recording started on both clocks, the
  SLAM settings, and each lidar's settings (its mount) as SLAM had them when
  its first cloud was recorded (again whenever they change).
- ``lidar-<name>.pcds``: every cloud read from that lidar, its bytes as the
  driver sent them, one after another; ``lidar-<name>.jsonl`` says where each
  one starts and when it was asked for (``sent``), arrived (``got``, and
  ``got_wall`` on the wall clock) and was measured (``captured``: by the
  driver's capture stamp, ``null`` without one). SLAM times a cloud by
  ``captured`` when there is one, else by ``sent``.
- ``odom.jsonl``: every odometry reading, with the lean SLAM levels by.
- ``lean.jsonl``: the lean sensor's raw readings (``lean_sensor``).
- ``used.jsonl``: each scan the SLAM engine took, by when it was measured.
- ``pose.jsonl``: SLAM's pose each time it moved.

Times are ``time.monotonic()`` seconds on the module's process, except
``got_wall``; ``meta.json`` gives both clocks at the start.
``tools/navstack_recording.py`` turns a folder into a run the replay harness
reads.

Recording is off unless the SLAM service's ``record`` is true, or a
``record_start`` DoCommand turned it on (until ``record_stop`` or the module
restarts). It never holds up SLAM: a writer thread does the writing, and
when it falls behind, readings are dropped and counted. It stops by itself,
and says so in the log and in ``status()``, once the folder reaches
``record_max_gb`` or the disk has less than ``record_min_free_gb`` free.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

FORMAT = "nav-stack-recording"
VERSION = 1

_STOP = object()


def _num(value) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _plain(obj, depth: int = 0):
    """``obj`` as JSON values: dataclasses as dicts, the rest as text.

    Field by field, never copying: a live SLAM config can hold objects that
    cannot be copied (on an AgiBot X2, an asyncio task), and
    ``dataclasses.asdict`` deep-copies every value.
    """
    if depth > 8:
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _plain(getattr(obj, f.name, None), depth + 1)
            for f in dataclasses.fields(obj)
        }
    if isinstance(obj, dict):
        return {str(k): _plain(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v, depth + 1) for v in obj]
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    try:
        return str(obj)
    except Exception:  # noqa: BLE001
        return type(obj).__name__


def _plain_or_note(obj):
    """``_plain(obj)``, or a note saying why not: the settings never stop a recording."""
    try:
        return _plain(obj)
    except Exception as exc:  # noqa: BLE001
        return {"unrecorded": f"{type(exc).__name__}: {exc}"}


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)) or "lidar"


class SlamRecorder:
    """Writes SLAM's sensor readings to a new folder under ``root``."""

    QUEUE = 512
    # How often the writer checks the folder's size against the disk.
    CHECK_S = 2.0

    def __init__(
        self,
        root: str,
        *,
        config: Any = None,
        max_gb: float = 20.0,
        min_free_gb: float = 5.0,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._log_fn = log
        self._max_bytes = int(float(max_gb) * 1e9)
        self._min_free = int(float(min_free_gb) * 1e9)
        started_wall = time.time()
        self.started_mono = time.monotonic()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(started_wall))
        root_path = Path(root).expanduser()
        folder = root_path / stamp
        n = 1
        while folder.exists():
            n += 1
            folder = root_path / f"{stamp}-{n}"
        folder.mkdir(parents=True)
        self.dir = folder
        self._meta = {
            "format": FORMAT,
            "version": VERSION,
            "started_wall": started_wall,
            "started_mono": self.started_mono,
            "config": _plain_or_note(config) if config is not None else None,
            "lidars": {},
        }
        self._write_meta()
        self._queue: "queue.Queue" = queue.Queue(maxsize=self.QUEUE)
        self._lock = threading.Lock()
        self._bytes = 0
        self._counts: dict = {}
        self._dropped: dict = {}
        self._stopped: Optional[str] = None
        self._closed = False
        self._files: dict = {}
        self._offsets: dict = {}
        self._lidar_seen: dict = {}
        self._thread = threading.Thread(
            target=self._run, name="slam-recorder", daemon=True
        )
        self._thread.start()
        self._log(f"recording SLAM's sensor readings to {self.dir}")

    # -- what SLAM reads --------------------------------------------------------
    def cloud(
        self,
        name: str,
        raw: bytes,
        *,
        sent: Optional[float],
        got: float,
        got_wall: Optional[float] = None,
        captured: Optional[float] = None,
        lidar: Any = None,
    ) -> None:
        """One cloud as the driver sent it, and when it was asked for, arrived and was measured."""
        if not raw:
            return
        self._put(
            "cloud",
            (
                str(name),
                bytes(raw),
                {
                    "sent": _num(sent),
                    "got": _num(got),
                    "got_wall": _num(got_wall),
                    "captured": _num(captured),
                },
                lidar,
            ),
        )

    def odom(self, t: float, reading: Any) -> None:
        """One odometry reading (``conv.OdomReading``), taken at monotonic ``t``."""
        pose = getattr(reading, "pose", None)
        row = {
            "t": _num(t),
            "vx": _num(getattr(reading, "vx", None)),
            "vy": _num(getattr(reading, "vy", None)),
            "vtheta": _num(getattr(reading, "vtheta", None)),
            "x": _num(getattr(pose, "x", None)),
            "y": _num(getattr(pose, "y", None)),
            "theta": _num(getattr(pose, "theta", None)),
            "heading": _num(getattr(reading, "heading_rad", None)),
            "yaw_integrated": _num(getattr(reading, "yaw_integrated", None)),
            "roll": _num(getattr(reading, "roll", None)),
            "pitch": _num(getattr(reading, "pitch", None)),
        }
        self._put("odom", row)

    def lean(self, t: float, accel, gyro) -> None:
        """The lean sensor's raw reading: acceleration (m/s^2) and angular velocity as reported (deg/s)."""
        row = {
            "t": _num(t),
            "accel": [_num(getattr(accel, k, None)) for k in "xyz"],
            "gyro_deg_s": [_num(getattr(gyro, k, None)) for k in "xyz"],
        }
        self._put("lean", row)

    def used(self, t: float, captured: Optional[float]) -> None:
        """The SLAM engine took a new scan at ``t``, measured at ``captured``."""
        self._put("used", {"t": _num(t), "captured": _num(captured)})

    def pose(self, t: float, anchor: Any) -> None:
        """SLAM's pose moved: ``anchor`` is ``(pose, odom_at, turn_done_at, generation)``."""
        try:
            pose, odom_at, _done, generation = anchor
        except (TypeError, ValueError):
            return
        row = {
            "t": _num(t),
            "x": _num(getattr(pose, "x", None)),
            "y": _num(getattr(pose, "y", None)),
            "theta": _num(getattr(pose, "theta", None)),
            "odom_at": _num(odom_at),
            "generation": generation if isinstance(generation, int) else None,
        }
        self._put("pose", row)

    # -- state ------------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            return {
                "active": not self._closed and self._stopped is None,
                "dir": str(self.dir),
                "bytes": self._bytes,
                "recorded": dict(self._counts),
                "dropped": dict(self._dropped),
                "stopped": self._stopped,
            }

    def close(self, timeout: float = 5.0) -> None:
        """Write what is queued and close the files; readings after this are ignored."""
        self._closed = True
        try:
            self._queue.put(_STOP, timeout=timeout)
        except queue.Full:
            pass
        self._thread.join(timeout)

    # -- the writer -------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self._log_fn is not None:
            try:
                self._log_fn(msg)
            except Exception:  # noqa: BLE001
                pass

    def _put(self, kind: str, item) -> None:
        if self._closed or self._stopped is not None:
            return
        try:
            self._queue.put_nowait((kind, item))
        except queue.Full:
            with self._lock:
                self._dropped[kind] = self._dropped.get(kind, 0) + 1

    def _write_meta(self) -> None:
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self._meta, indent=1))
        os.replace(tmp, self.dir / "meta.json")

    def _file(self, name: str, mode: str = "a"):
        f = self._files.get(name)
        if f is None:
            f = open(self.dir / name, mode + ("b" if name.endswith(".pcds") else ""))
            self._files[name] = f
        return f

    def _line(self, name: str, row: dict) -> int:
        text = json.dumps(row, separators=(",", ":")) + "\n"
        self._file(name).write(text)
        return len(text)

    def _write(self, kind: str, item) -> int:
        if kind == "cloud":
            name, raw, times, lidar = item
            safe = _safe_name(name)
            if lidar is not None:
                plain = _plain_or_note(lidar)
                if self._lidar_seen.get(name) != plain:
                    self._lidar_seen[name] = plain
                    self._meta["lidars"][name] = {"file": safe, "settings": plain}
                    self._write_meta()
            data = f"lidar-{safe}.pcds"
            offset = self._offsets.get(data, 0)
            self._file(data).write(raw)
            self._offsets[data] = offset + len(raw)
            row = dict(times, offset=offset, bytes=len(raw))
            return len(raw) + self._line(f"lidar-{safe}.jsonl", row)
        return self._line(f"{kind}.jsonl", item)

    def _stop(self, why: str) -> None:
        with self._lock:
            if self._stopped is not None:
                return
            self._stopped = why
        for f in self._files.values():  # the writer thread's own files
            try:
                f.flush()
            except Exception:  # noqa: BLE001
                pass
        self._log(f"SLAM recording stopped: {why} ({self.dir})")

    def _run(self) -> None:
        checked = 0.0
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            if self._stopped is not None:
                continue
            kind, payload = item
            try:
                wrote = self._write(kind, payload)
            except Exception as exc:  # noqa: BLE001 - a full disk, a removed folder
                self._stop(f"could not write: {exc}")
                continue
            with self._lock:
                self._bytes += wrote
                self._counts[kind] = self._counts.get(kind, 0) + 1
                written = self._bytes
            now = time.monotonic()
            if now - checked >= self.CHECK_S:
                checked = now
                for f in self._files.values():
                    f.flush()
                if written >= self._max_bytes:
                    self._stop(f"reached record_max_gb ({written / 1e9:.1f} GB)")
                else:
                    try:
                        free = shutil.disk_usage(self.dir).free
                    except OSError:
                        free = None
                    if free is not None and free < self._min_free:
                        self._stop(
                            f"the disk has {free / 1e9:.1f} GB free, under record_min_free_gb"
                        )
        for f in self._files.values():
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        self._files.clear()
