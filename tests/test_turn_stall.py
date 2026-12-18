"""In-place turns that do not turn the base.

On 2026-12-18 an X2 stood for over 90 s while nav commanded a 0.6 rad/s turn
in place: its walking controller does not turn from standing below about that
rate, and the stall watch restarts its own timer whenever the nose is clear.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.geom import conversions as conv
from src.nav.control import turn_stall as ts
from src.nav.control.goal_episode import GoalEpisode
from src.nav.motion.simple_motion import DriveCommand


class _Nav:
    def __init__(self, max_turn=0.9):
        self._follower = SimpleNamespace(
            motion=SimpleNamespace(max_angular_rad_s=max_turn)
        )
        self.stops = 0
        self.status = {}
        self._status = SimpleNamespace(progress={})
        self._world = SimpleNamespace(stop=self._stop)

    def _stop(self):
        self.stops += 1

    def _note_base_stopped(self):
        pass

    def _set_status(self, **kw):
        self.status.update(kw)
        for k, v in kw.items():
            setattr(self._status, k, v)


def _tick(now, theta, w=-0.6, vx=0.0):
    return SimpleNamespace(
        now=now,
        pose=conv.Pose2D(0.0, 0.0, theta),
        cmd=DriveCommand(vx, 0.0, w, False),
        progress={},
        loc_hold_motion=False,
    )


def _ep():
    return GoalEpisode(deadline=1e9, last_replan=0.0, last_progress_at=0.0)


def _run(nav, ep, seconds, *, theta_of=lambda t: 0.0, w=-0.6, dt=0.1, t0=0.0):
    """Run ticks; return the commands sent and whether the goal was aborted."""
    sent = []
    t = t0
    while t < t0 + seconds:
        tick = _tick(t, theta_of(t), w=w)
        r = ts.run_turn_stall(nav, ep, tick)
        sent.append(tick.cmd.vtheta)
        if r.abort:
            return sent, True, t
        t += dt
    return sent, False, t


def test_a_turn_that_turns_is_left_alone():
    nav, ep = _Nav(), _ep()
    sent, aborted, _ = _run(nav, ep, 20.0, theta_of=lambda t: -0.6 * t)
    assert not aborted
    assert all(w == pytest.approx(-0.6) for w in sent)
    assert nav.stops == 0


def test_a_stalled_turn_is_asked_faster_then_restarted_then_failed():
    nav, ep = _Nav(max_turn=0.9), _ep()
    sent, aborted, t_end = _run(nav, ep, 60.0)
    assert aborted
    # Faster in steps, never past the top rate, in the same direction.
    assert max(abs(w) for w in sent) == pytest.approx(0.9)
    assert all(w <= 0.0 for w in sent)
    assert any(-0.9 < w < -0.6 for w in sent)
    # One stop to restart the turn, one when it gave up.
    assert nav.stops == 2
    assert nav.status["state"] == "failed"
    assert "did not turn" in nav.status["error_msg"]
    # 0.6 -> 0.75 -> 0.9: three windows, the restart, one more window.
    assert t_end == pytest.approx(4 * ts._WINDOW_S + ts._RESTART_PAUSE_S, abs=0.5)  # noqa: SLF001


def test_at_the_top_rate_already_it_restarts_once_then_fails():
    nav, ep = _Nav(max_turn=0.75), _ep()
    sent, aborted, t_end = _run(nav, ep, 30.0, w=-0.75)
    assert aborted
    assert min(sent) == pytest.approx(-0.75)
    assert 0.0 in sent  # the pause before starting again
    assert t_end == pytest.approx(2 * ts._WINDOW_S + ts._RESTART_PAUSE_S, abs=0.5)  # noqa: SLF001


def test_the_boost_that_got_it_turning_is_kept():
    nav, ep = _Nav(max_turn=0.9), _ep()
    start = {"t": None}

    def theta(t):
        # Stands still until asked faster, then turns.
        if ep.turn_stall.boost_rad_s > 0 and start["t"] is None:
            start["t"] = t
        return 0.0 if start["t"] is None else -0.7 * (t - start["t"])

    sent, aborted, _ = _run(nav, ep, 20.0, theta_of=theta)
    assert not aborted
    assert nav.stops == 0
    assert sent[-1] == pytest.approx(-0.75)


def test_driving_or_holding_clears_the_watch():
    nav, ep = _Nav(), _ep()
    _run(nav, ep, ts._WINDOW_S + 0.2)  # noqa: SLF001
    assert ep.turn_stall.boost_rad_s > 0
    tick = _tick(10.0, 0.0, w=0.2, vx=0.2)
    ts.run_turn_stall(nav, ep, tick)
    assert ep.turn_stall.boost_rad_s == 0
    assert tick.cmd.vtheta == pytest.approx(0.2)


def test_turning_the_other_way_starts_over():
    nav, ep = _Nav(), _ep()
    _run(nav, ep, ts._WINDOW_S + 0.2)  # noqa: SLF001
    assert ep.turn_stall.boost_rad_s > 0
    tick = _tick(10.0, 0.0, w=0.6)
    ts.run_turn_stall(nav, ep, tick)
    assert ep.turn_stall.boost_rad_s == 0
    assert tick.cmd.vtheta == pytest.approx(0.6)
    assert math.copysign(1, tick.cmd.vtheta) == 1
