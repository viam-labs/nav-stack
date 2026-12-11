"""The sensors SLAM reads when its engine runs in its own process.

The module's process keeps the Viam connection and reads the lidars and the
odometry (``process_host``). Odometry readings are sent over as they are
taken. A scan is sent when the engine asks for one: each turn's fresh read
asks the module for its newest scan and waits a moment for the answer, so the
engine gets the scan the module has at that moment, as it would in the
module's process, and no scan crosses that the engine will not look at.

The engine reads through the calls it makes on ``BuiltinSensors``, with the
same meaning: a scan comes back as the same object until a new one arrives,
and ``get_odom`` returns a reading once.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Optional

from ..geom import conversions as conv
from .odom_samples import sample_at as _sample_at


class FedSensors:
    """Scans and odometry sent by the module, read the way the engine reads sensors."""

    # Odometry readings kept for ``odom_motion_since_taken``.
    HISTORY = 400
    # How long a fresh read waits for the module's answer. The module answers
    # in a few milliseconds; the engine's turn must not hang on it.
    SCAN_WAIT_S = 0.05

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answered = threading.Condition(self._lock)
        self._ask = None
        self._ask_seq = 0
        self._answer_seq = 0
        self._answer = "same"
        self._reads = {"asked": 0, "new": 0, "same": 0, "none": 0, "late": 0}
        self._wait_sum_s = 0.0
        self._wait_max_s = 0.0
        self._scan: Optional[conv.LaserScan2D] = None
        self._scan_first_seen_at = math.nan
        self._scan_captured_at = math.nan
        self._frames: list = []
        self._odom: deque = deque(maxlen=self.HISTORY)
        self._odom_seq = 0
        self._taken_seq = 0
        self._taken: Optional[tuple] = None
        self._odom_status: dict = {}

    def feed(self, msg: dict) -> None:
        """Take what the module sent: a new scan and/or odometry readings."""
        with self._lock:
            if "scan" in msg:
                self._scan = msg["scan"]
                self._scan_first_seen_at = float(msg["scan_first_seen_at"])
                self._scan_captured_at = float(msg["scan_captured_at"])
                self._frames = list(msg.get("frames") or [])
            for at, reading in msg.get("odom", ()):
                self._odom.append((float(at), reading))
                self._odom_seq += 1
            if "odom_status" in msg:
                self._odom_status = dict(msg["odom_status"] or {})

    # -- scans ----------------------------------------------------------------
    def ask_with(self, ask) -> None:
        """Have each fresh read ask the module for its newest scan: ``ask(seq, max_age_s)``."""
        self._ask = ask

    def answer(self, seq: int, status: str, msg: dict) -> None:
        """The module's answer to request ``seq``.

        ``status`` is what its own fresh read gave: ``new`` (the scan is in
        ``msg``), ``same`` (the scan sent last is still its newest) or
        ``none`` (it has no fresh scan). ``msg`` may carry odometry too.
        """
        self.feed(msg)
        with self._answered:
            if seq > self._answer_seq:
                self._answer_seq, self._answer = int(seq), str(status)
            self._answered.notify_all()

    def _ask_module(self, max_age_s: float) -> Optional[str]:
        """Ask for the module's newest scan and wait a moment: its answer, or ``late``."""
        ask = self._ask
        if ask is None:
            return None
        began = time.monotonic()
        with self._answered:
            self._ask_seq += 1
            seq = self._ask_seq
        try:
            ask(seq, float(max_age_s))
        except Exception:  # noqa: BLE001 - the module has gone
            return None
        with self._answered:
            self._answered.wait_for(
                lambda: self._answer_seq >= seq, timeout=self.SCAN_WAIT_S
            )
            status = self._answer if self._answer_seq >= seq else "late"
            waited = time.monotonic() - began
            self._reads["asked"] += 1
            self._reads[status] = self._reads.get(status, 0) + 1
            self._wait_sum_s += waited
            self._wait_max_s = max(self._wait_max_s, waited)
        return status

    def scan_reads(self) -> dict:
        """How the engine's fresh reads went, and how long they waited on the module."""
        with self._lock:
            out = dict(self._reads)
            asked = max(1, out["asked"])
            out["wait_avg_ms"] = round(1000.0 * self._wait_sum_s / asked, 2)
            out["wait_max_ms"] = round(1000.0 * self._wait_max_s, 2)
        return out

    def get_scan(
        self, max_age_s: float = 2.0, *, fresh: bool = False
    ) -> Optional[conv.LaserScan2D]:
        """The newest scan, if it was first seen within ``max_age_s``.

        As ``BuiltinSensors.get_scan``: a fresh read gets ``None`` once the
        scan is too old, any other read gets the last scan known. A fresh
        read first asks the module for its newest scan (``ask_with``); if the
        answer is late, the scan already here stands in.
        """
        if fresh and self._ask_module(max_age_s) == "none":
            return None
        with self._lock:
            scan = self._scan
            seen = self._scan_first_seen_at
        if scan is None:
            return None
        if time.monotonic() - seen <= max_age_s or not fresh:
            return scan
        return None

    def scan_age_s(self) -> float:
        with self._lock:
            if self._scan is None:
                return math.nan
            return max(0.0, time.monotonic() - self._scan_first_seen_at)

    def scan_captured_at(self) -> float:
        with self._lock:
            return math.nan if self._scan is None else self._scan_captured_at

    def mapping_frames(self) -> list:
        with self._lock:
            return list(self._frames)

    # -- odometry -------------------------------------------------------------
    def get_odom(self) -> Optional[conv.OdomReading]:
        """The newest reading not yet returned, else ``None``."""
        with self._lock:
            if not self._odom or self._odom_seq == self._taken_seq:
                return None
            self._taken_seq = self._odom_seq
            self._taken = self._odom[-1]
            return self._taken[1]

    def odom_taken_at(self) -> Optional[float]:
        """When the reading ``get_odom`` last returned was taken."""
        with self._lock:
            return None if self._taken is None else self._taken[0]

    def odom_motion_since_taken(
        self, t: Optional[float] = None
    ) -> Optional[tuple[conv.Pose2D, float, float]]:
        """As ``BuiltinSensors.odom_motion_since_taken``, from the readings sent."""
        with self._lock:
            taken = self._taken
            hist = list(self._odom)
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

    def odom_status(self) -> dict:
        with self._lock:
            return dict(self._odom_status)
