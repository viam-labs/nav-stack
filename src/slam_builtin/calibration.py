"""Learns a lidar's delay and the wheel odometry's scale while localizing.

A local fit of a scan to the map says where the robot was when the scan was
taken. Odometry says how it moved, on the engine's own clock. Over pairs of
good fits a fraction of a second apart:

- the **delay** is the shift of odometry that best lines its turns up with
  the turns between the fits (a scan stamped late describes the robot as it
  was that much earlier);
- the **turn scale** is odometry's turn over the fitted turn at that shift,
  and the **distance scale** the same for distance on straight stretches.

It also measures how far odometry, so corrected, wanders between good fits
a few seconds apart: the **drift scale** is how many times faster than the
engine's default drift radius it wanders (95th percentile, never below 1),
so a robot whose wheels slip gets a wider radius instead of refused
corrections.

Nothing here needs ground truth. On LILocBench it learned 95 ms and 0.985
where ground truth says 100-110 ms and 0.985, the same answer from each
third of a 10-minute run.

The learner sees raw odometry (the engine's chain before any correction),
so applying what it learned does not feed back into what it learns.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..geom import conversions as conv

# Candidate delays: 0 to 250 ms in 10 ms steps, refined between steps.
SHIFTS_S = np.round(np.arange(0.0, 0.2501, 0.01), 3)

FILE_NAME = "sensor_calibration.json"


@dataclass(frozen=True)
class Calibration:
    """What has been learned, and whether it is to be used."""

    delay_s: float = 0.0
    # Odometry over truth: below 1 odometry under-reports.
    turn_scale: float = 1.0
    dist_scale: float = 1.0
    turn_seen_deg: float = 0.0
    pairs: int = 0
    confident: bool = False
    # How many times faster than the default radius odometry drifts here.
    drift_scale: float = 1.0
    drift_windows: int = 0

    @property
    def turn_correction(self) -> float:
        return 1.0 / self.turn_scale if self.confident else 1.0

    @property
    def dist_correction(self) -> float:
        return 1.0 / self.dist_scale if self.confident else 1.0

    @property
    def applied_delay_s(self) -> float:
        return self.delay_s if self.confident else 0.0

    @property
    def applied_drift_scale(self) -> float:
        return self.drift_scale if self.confident else 1.0


class TimingCalibrator:
    """Sums over pairs of good fits, forgotten slowly; the estimate on demand."""

    # A fit counts when this share of the scan's returns sit on the walls:
    # on LILocBench such fits were within 9 cm of the truth on every run.
    MIN_SHARE = 0.7
    # Pairs of fits this far apart; farther, odometry is no longer in memory.
    MIN_GAP_S = 0.15
    MAX_GAP_S = 1.0
    # Older pairs fade with this time constant (a robot's odometry changes
    # with load, tires and floor; its lidar delay with firmware).
    MEMORY_S = 600.0
    # Used once this much turning has been seen in pairs (two full turns).
    CONFIDENT_TURN_RAD = 4.0 * math.pi
    # A pair counts toward distance when it turned less than this.
    STRAIGHT_RAD = math.radians(2.0)
    MIN_STEP_M = 0.05
    # What is plausible; anything outside is not used.
    MAX_DELAY_S = 0.25
    SCALE_RANGE = (0.8, 1.25)
    # Drift windows: two good fits this far apart, over this much motion.
    WINDOW_S = (2.0, 4.0)
    WINDOW_MIN_M = 1.0
    WINDOW_MIN_RAD = math.radians(45.0)
    # Windows start and end on fits this good: a fit that leaves a fifth of
    # the scan off the walls (furniture moved) can be off by more than
    # odometry drifts, and would be counted against odometry.
    WINDOW_MIN_SHARE = 0.8
    # Each fit is a few centimeters off by itself; that is not odometry's.
    FIT_NOISE_M = 0.03
    FIT_NOISE_RAD = math.radians(1.0)
    DRIFT_WINDOWS_NEEDED = 30
    DRIFT_SCALE_MAX = 5.0

    def __init__(
        self,
        *,
        per_m: float = 0.03,
        m_per_rad: float = 0.02,
        yaw_per_rad: float = 0.05,
        yaw_per_m: float = math.radians(0.5),
    ) -> None:
        """The ``per_*`` rates are the engine's default drift radius growth."""
        self._rates = (per_m, m_per_rad, yaw_per_rad, yaw_per_m)
        self._recent: deque = deque(maxlen=64)
        self._drift: deque = deque(maxlen=400)
        n = SHIFTS_S.size
        self._od = np.zeros(n)
        self._oo = np.zeros(n)
        self._dd = 0.0
        self._dist_od = np.zeros(n)
        self._dist_dd = 0.0
        self._turn_seen = 0.0
        self._pairs = 0
        self._prev: Optional[tuple] = None
        self._estimate = Calibration()

    def add(
        self,
        t: float,
        pose: conv.Pose2D,
        share: float,
        raw_at: Callable[[float], Optional[conv.Pose2D]],
    ) -> None:
        """A fit of the scan stamped ``t`` (unshifted) placed the robot at ``pose``.

        ``raw_at(t)`` is the raw odometry chain at engine time ``t``, or None
        when that is out of memory.
        """
        if not (math.isfinite(t) and math.isfinite(share)) or share < self.MIN_SHARE:
            return
        if share >= self.WINDOW_MIN_SHARE:
            self._note_drift(t, pose, raw_at)
            self._recent.append((t, pose))
        prev, self._prev = self._prev, (t, pose)
        if prev is None:
            return
        ta, pa = prev
        gap = t - ta
        if not (self.MIN_GAP_S <= gap <= self.MAX_GAP_S):
            return
        do = np.empty(SHIFTS_S.size)
        dist_o = np.empty(SHIFTS_S.size)
        for k, s in enumerate(SHIFTS_S):
            ra, rb = raw_at(ta - s), raw_at(t - s)
            if ra is None or rb is None:
                return
            do[k] = conv.normalize_angle(rb.theta - ra.theta)
            dist_o[k] = math.hypot(rb.x - ra.x, rb.y - ra.y)
        df = conv.normalize_angle(pose.theta - pa.theta)
        dist_f = math.hypot(pose.x - pa.x, pose.y - pa.y)
        keep = math.exp(-gap / self.MEMORY_S)
        self._od = keep * self._od + do * df
        self._oo = keep * self._oo + do * do
        self._dd = keep * self._dd + df * df
        self._turn_seen = keep * self._turn_seen + abs(df)
        self._dist_od *= keep
        self._dist_dd *= keep
        if abs(df) < self.STRAIGHT_RAD and dist_f > self.MIN_STEP_M:
            self._dist_od += dist_o * dist_f
            self._dist_dd += dist_f * dist_f
        self._pairs += 1
        self._estimate = self._solve()

    def estimate(self) -> Calibration:
        return self._estimate

    def _note_drift(
        self,
        t: float,
        pose: conv.Pose2D,
        raw_at: Callable[[float], Optional[conv.Pose2D]],
    ) -> None:
        """How far corrected odometry wandered since a good fit a few seconds ago."""
        lo, hi = self.WINDOW_S
        start = next(((ta, pa) for ta, pa in self._recent if lo <= t - ta <= hi), None)
        if start is None:
            return
        ta, pa = start
        est = self._estimate
        shift = est.delay_s if 0.0 <= est.delay_s <= self.MAX_DELAY_S else 0.0
        ra, rb = raw_at(ta - shift), raw_at(t - shift)
        if ra is None or rb is None:
            return
        odo = conv.compose_poses(conv.invert_pose(ra), rb)
        k_d = 1.0 / est.dist_scale if est.dist_scale > 0 else 1.0
        k_t = 1.0 / est.turn_scale if est.turn_scale > 0 else 1.0
        fit = conv.compose_poses(conv.invert_pose(pa), pose)
        path = math.hypot(fit.x, fit.y)
        turn = abs(fit.theta)
        if path < self.WINDOW_MIN_M and turn < self.WINDOW_MIN_RAD:
            return
        e_xy = math.hypot(fit.x - k_d * odo.x, fit.y - k_d * odo.y)
        e_yaw = abs(conv.normalize_angle(fit.theta - k_t * odo.theta))
        per_m, m_per_rad, yaw_per_rad, yaw_per_m = self._rates
        allow_xy = per_m * path + m_per_rad * turn
        allow_yaw = yaw_per_rad * turn + yaw_per_m * path
        ratio = max(
            max(0.0, e_xy - self.FIT_NOISE_M) / max(allow_xy, 1e-6),
            max(0.0, e_yaw - self.FIT_NOISE_RAD) / max(allow_yaw, 1e-6),
        )
        self._drift.append(ratio)

    def _solve(self) -> Calibration:
        if self._dd <= 0.0:
            return Calibration(pairs=self._pairs)
        resid = self._oo - self._od**2 / self._dd
        i = int(np.argmin(resid))
        delay = float(SHIFTS_S[i])
        if 0 < i < SHIFTS_S.size - 1:
            # Between grid steps: the vertex of the parabola through three.
            a, b, c = resid[i - 1], resid[i], resid[i + 1]
            den = a - 2.0 * b + c
            if den > 0.0:
                step = float(SHIFTS_S[1] - SHIFTS_S[0])
                delay += 0.5 * step * (a - c) / den
        turn = float(self._od[i] / self._dd)
        dist = float(self._dist_od[i] / self._dist_dd) if self._dist_dd > 0.0 else 1.0
        lo, hi = self.SCALE_RANGE
        plausible = (
            0.0 <= delay <= self.MAX_DELAY_S and lo <= turn <= hi and lo <= dist <= hi
        )
        windows = len(self._drift)
        drift = 1.0
        if windows >= self.DRIFT_WINDOWS_NEEDED:
            drift = float(
                min(self.DRIFT_SCALE_MAX, max(1.0, np.percentile(self._drift, 95)))
            )
        return Calibration(
            drift_scale=round(drift, 3),
            drift_windows=windows,
            delay_s=round(delay, 4),
            turn_scale=round(turn, 4),
            dist_scale=round(dist, 4),
            turn_seen_deg=round(math.degrees(self._turn_seen), 1),
            pairs=self._pairs,
            confident=plausible and self._turn_seen >= self.CONFIDENT_TURN_RAD,
        )


def load(folder: Path) -> Optional[Calibration]:
    """A calibration saved earlier in ``folder``, if any."""
    path = Path(folder) / FILE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        fields = {k: data[k] for k in Calibration.__dataclass_fields__ if k in data}
        return Calibration(**fields)
    except (OSError, ValueError, TypeError):
        return None


def save(folder: Path, cal: Calibration) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / FILE_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({**asdict(cal), "saved_unix": time.time()}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
