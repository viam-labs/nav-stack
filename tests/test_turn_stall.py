"""In-place turns that do not turn the base.

On 2026-12-18 an X2 stood for over 90 s while nav commanded a 0.6 rad/s turn
in place: its walking controller does not turn from standing below about that
rate, and the stall watch restarts its own timer whenever the nose is clear.
Later that day it stalled partway through turns straight out of walking, while
every turn from standing (its controller back in its standing mode) turned.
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
    def __init__(self, max_turn=0.9, *, settle=0.0, pause=2.0, restarts=3):
        self._follower = SimpleNamespace(
            motion=SimpleNamespace(max_angular_rad_s=max_turn)
        )
        self._pivot_settle_s = settle
        self._turn_restart_pause_s = pause
        self._turn_restarts = restarts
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


W = ts._WINDOW_S  # noqa: SLF001


def test_a_stalled_turn_is_asked_faster_then_restarted_then_failed():
    nav, ep = _Nav(max_turn=0.9), _ep()
    sent, aborted, t_end = _run(nav, ep, 60.0)
    assert aborted
    # Faster in steps, never past the top rate, in the same direction.
    assert max(abs(w) for w in sent) == pytest.approx(0.9)
    assert all(w <= 0.0 for w in sent)
    assert any(-0.9 < w < -0.6 for w in sent)
    # Three stops to restart the turn, one when it gave up.
    assert nav.stops == 4
    assert nav.status["state"] == "failed"
    assert "did not turn" in nav.status["error_msg"]
    assert "after 3 restart(s)" in nav.status["error_msg"]
    # 0.6 -> 0.75 -> 0.9: three windows, then three (pause + window).
    # Each window ends on the first 0.1 s tick past it.
    assert t_end == pytest.approx(3 * W + 3 * (2.0 + W), abs=0.8)


def test_at_the_top_rate_already_it_restarts_then_fails():
    nav, ep = _Nav(max_turn=0.75, pause=1.5, restarts=2), _ep()
    sent, aborted, t_end = _run(nav, ep, 30.0, w=-0.75)
    assert aborted
    assert min(sent) == pytest.approx(-0.75)
    # The base stands still for the whole pause before each new start.
    zeros = sum(1 for w in sent if w == 0.0)
    assert zeros == pytest.approx(2 * 1.5 / 0.1, abs=2)
    assert t_end == pytest.approx(W + 2 * (1.5 + W), abs=0.5)


def test_no_restarts_fails_after_one_window_at_the_top_rate():
    nav, ep = _Nav(max_turn=0.75, restarts=0), _ep()
    sent, aborted, t_end = _run(nav, ep, 30.0, w=-0.75)
    assert aborted
    assert 0.0 not in sent
    assert nav.stops == 1
    assert t_end == pytest.approx(W, abs=0.3)


def test_a_restart_that_gets_it_turning_carries_on():
    nav, ep = _Nav(max_turn=0.75), _ep()

    def theta(t):
        # Stuck until the first restart's pause is over, then turns.
        if ep.turn_stall.restarts == 0 or ep.turn_stall.pause_until is not None:
            return 0.0
        return -0.7 * (t - 4.5)

    sent, aborted, _ = _run(nav, ep, 20.0, theta_of=theta, w=-0.75)
    assert not aborted
    assert ep.turn_stall.restarts == 1
    assert sent[-1] == pytest.approx(-0.75)


def test_rocking_the_wrong_way_is_not_turning():
    # After the X2's restart on 2026-12-18 it rocked 7 deg against the turn
    # and back while a right turn was commanded.
    nav, ep = _Nav(max_turn=0.75, restarts=0), _ep()
    sent, aborted, _ = _run(
        nav, ep, 10.0, theta_of=lambda t: math.radians(7.0) * min(t, 1.0), w=-0.75
    )
    assert aborted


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


def _drive_then_turn(nav, ep, *, drive_s, gap_s=0.0, turn_s=6.0, dt=0.1):
    """Drive forward, optionally stand still, then ask an in-place turn."""
    sent = []
    t = 0.0
    while t < drive_s:
        tick = _tick(t, 0.0, w=0.0, vx=0.3)
        ts.run_turn_stall(nav, ep, tick)
        t += dt
    end_drive = t
    while t < end_drive + gap_s:
        tick = _tick(t, 0.0, w=0.0, vx=0.0)
        ts.run_turn_stall(nav, ep, tick)
        t += dt
    start_turn = t
    while t < start_turn + turn_s:
        # The body turns once asked (and keeps turning).
        tick = _tick(t, -0.5 * max(0.0, t - start_turn - 1.0), w=-0.75)
        ts.run_turn_stall(nav, ep, tick)
        sent.append((round(t - start_turn, 2), tick.cmd.vtheta))
        t += dt
    return end_drive, start_turn, sent


def test_pivot_settle_stands_still_before_turning_out_of_driving():
    nav, ep = _Nav(max_turn=0.75, settle=2.0), _ep()
    end_drive, start_turn, sent = _drive_then_turn(nav, ep, drive_s=3.0)
    held = [t for t, w in sent if w == 0.0]
    # Still from the last driving tick until 2 s after it.
    assert held and held[0] == 0.0
    assert max(held) == pytest.approx(2.0 - (start_turn - end_drive) - 0.1, abs=0.15)
    assert sent[-1][1] == pytest.approx(-0.75)
    assert ep.turn_stall.settles == 1
    assert nav.stops == 0


def test_pivot_settle_skips_a_base_that_has_stood_long_enough():
    nav, ep = _Nav(max_turn=0.75, settle=2.0), _ep()
    _, _, sent = _drive_then_turn(nav, ep, drive_s=3.0, gap_s=2.5)
    assert all(w == pytest.approx(-0.75) for _, w in sent)
    assert ep.turn_stall.settles == 0


def test_pivot_settle_off_by_default():
    nav, ep = _Nav(max_turn=0.75), _ep()
    _, _, sent = _drive_then_turn(nav, ep, drive_s=3.0)
    assert sent[0][1] == pytest.approx(-0.75)
    assert ep.turn_stall.settles == 0


def test_settings_parse_from_builtin_config():
    from src.config import BuiltinNavConfig

    defaults = BuiltinNavConfig.from_dict({})
    assert defaults.pivot_settle_s == 0.0
    assert defaults.turn_restart_pause_s == 2.0
    assert defaults.turn_restarts == 3
    cfg = BuiltinNavConfig.from_dict(
        {"pivot_settle_s": 2, "turn_restart_pause_s": 1.5, "turn_restarts": 1}
    )
    assert cfg.pivot_settle_s == 2.0
    assert cfg.turn_restart_pause_s == 1.5
    assert cfg.turn_restarts == 1


def test_turning_the_other_way_starts_over():
    nav, ep = _Nav(), _ep()
    _run(nav, ep, ts._WINDOW_S + 0.2)  # noqa: SLF001
    assert ep.turn_stall.boost_rad_s > 0
    tick = _tick(10.0, 0.0, w=0.6)
    ts.run_turn_stall(nav, ep, tick)
    assert ep.turn_stall.boost_rad_s == 0
    assert tick.cmd.vtheta == pytest.approx(0.6)
    assert math.copysign(1, tick.cmd.vtheta) == 1
