"""Where the SLAM update loop's time goes, one turn at a time.

The loop records how long each step of a turn took (reading the scan and
odometry, waiting for the lock, matching, judging the fit, painting and its
parts), each without the steps it called. This keeps the last minute of turns
so ``get_status`` can say which step is slow on a robot, and a stall can say
what its turn was doing.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Deque, Dict, Mapping, Tuple

WINDOW_S = 60.0


class TickTiming:
    def __init__(self, window_s: float = WINDOW_S):
        self.window_s = float(window_s)
        self._ticks: Deque[Tuple[float, float, Dict[str, float]]] = deque()
        self._lock = threading.Lock()

    def add(self, at: float, total_s: float, phases: Mapping[str, float]) -> None:
        with self._lock:
            self._ticks.append((float(at), float(total_s), dict(phases)))
            while self._ticks and at - self._ticks[0][0] > self.window_s:
                self._ticks.popleft()

    def summary(self, now: float) -> Dict[str, object]:
        with self._lock:
            ticks = [t for t in self._ticks if now - t[0] <= self.window_s]
        if not ticks:
            return {"turns": 0, "window_s": self.window_s}
        totals = sorted(t[1] for t in ticks)
        names = sorted({name for _, _, phases in ticks for name in phases})
        steps = {}
        for name in names:
            vals = [phases.get(name, 0.0) for _, _, phases in ticks]
            steps[name] = {
                "avg_ms": round(1000.0 * sum(vals) / len(vals), 1),
                "max_ms": round(1000.0 * max(vals), 1),
            }
        at, total, phases = max(ticks, key=lambda t: t[1])
        return {
            "turns": len(ticks),
            "window_s": self.window_s,
            "avg_ms": round(1000.0 * sum(totals) / len(totals), 1),
            "p95_ms": round(
                1000.0 * totals[min(len(totals) - 1, int(0.95 * len(totals)))], 1
            ),
            "max_ms": round(1000.0 * totals[-1], 1),
            "steps": steps,
            "slowest": {
                "age_s": round(now - at, 1),
                "total_ms": round(1000.0 * total, 1),
                "steps_ms": _ms(phases),
                "untracked_ms": round(
                    1000.0 * max(0.0, total - sum(phases.values())), 1
                ),
            },
        }


def describe(
    total_s: float, steps: Mapping[str, float], *, floor_s: float = 0.05
) -> str:
    """``paint_draw 600 ms, fit 150 ms, untracked 60 ms``: the steps that mattered."""
    parts = [
        f"{name} {1000 * secs:.0f} ms"
        for name, secs in sorted(steps.items(), key=lambda kv: -kv[1])
        if secs >= floor_s
    ]
    rest = total_s - sum(steps.values())
    if rest >= floor_s:
        parts.append(f"untracked {1000 * rest:.0f} ms")
    return ", ".join(parts)


def _ms(phases: Mapping[str, float]) -> Dict[str, float]:
    return {
        n: round(1000.0 * s, 1)
        for n, s in sorted(phases.items(), key=lambda kv: -kv[1])
    }
