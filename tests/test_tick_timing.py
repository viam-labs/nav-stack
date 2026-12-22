"""Where the SLAM update loop's time goes: the steps of a turn."""

from __future__ import annotations

import threading
import time

import pytest

from src.slam_builtin.tick_timing import TickTiming, describe


def test_summary_of_the_last_minute():
    timing = TickTiming(window_s=60.0)
    timing.add(0.0, 0.10, {"scan_read": 0.02, "paint_draw": 0.05})
    timing.add(1.0, 1.20, {"scan_read": 0.02, "paint_draw": 0.90, "lock_wait": 0.20})
    timing.add(100.0, 0.08, {"scan_read": 0.03})
    out = timing.summary(100.0)
    # The first two turns are more than a minute old.
    assert out["turns"] == 1
    timing.add(101.0, 1.20, {"scan_read": 0.02, "paint_draw": 0.90, "lock_wait": 0.20})
    out = timing.summary(101.0)
    assert out["turns"] == 2
    assert out["max_ms"] == pytest.approx(1200.0)
    assert out["steps"]["paint_draw"] == {
        "avg_ms": pytest.approx(450.0),
        "max_ms": pytest.approx(900.0),
    }
    assert out["slowest"]["steps_ms"]["paint_draw"] == pytest.approx(900.0)
    assert out["slowest"]["untracked_ms"] == pytest.approx(80.0)
    assert TickTiming().summary(0.0)["turns"] == 0


def test_a_stalled_turn_is_described_by_the_steps_that_mattered():
    text = describe(1.25, {"paint_draw": 0.9, "fit": 0.15, "scan_read": 0.01})
    assert text == "paint_draw 900 ms, fit 150 ms, untracked 190 ms"


def test_the_engine_times_steps_exclusively_on_its_own_thread():
    from src.slam_builtin.engine import _step

    class _Engine:
        def __init__(self):
            self._loop_ident = threading.get_ident()
            self._tick_steps = {}
            self._step_stack = []

        def _add_step(self, name, secs):
            self._tick_steps[name] = self._tick_steps.get(name, 0.0) + secs

        @_step("outer")
        def outer(self):
            time.sleep(0.02)
            self.inner()

        @_step("inner")
        def inner(self):
            time.sleep(0.05)

    e = _Engine()
    e.outer()
    assert e._tick_steps["inner"] == pytest.approx(0.05, abs=0.02)
    assert e._tick_steps["outer"] == pytest.approx(0.02, abs=0.02)
    # Another thread's call is not the loop's turn.
    other = _Engine()
    other._loop_ident = -1
    other.outer()
    assert other._tick_steps == {}
