"""Learning a lidar's delay and the wheel odometry's scale from localizing fits."""

from __future__ import annotations

import math

import numpy as np

from src.geom import conversions as conv
from src.slam_builtin import calibration as cal
from src.slam_builtin.calibration import TimingCalibrator

DELAY_S = 0.08
TURN_SCALE = 0.98  # odometry turn over true turn
DIST_SCALE = 0.99


def _true_yaw(t: float) -> float:
    # Turns both ways, at up to about 50 deg/s, with straight stretches.
    return 1.5 * math.sin(0.35 * t) + 0.6 * math.sin(1.1 * t) * (math.sin(0.07 * t) > 0)


def _drive(
    seconds: float, *, delay: float = DELAY_S, share: float = 0.9, slip: float = 0.0
):
    """Odometry on the engine's clock and fits of scans stamped ``delay`` late.

    ``slip``: each second of turning, odometry's turn is off by a further
    random share this size (a skid-steer on a slippery floor).
    """
    dt = 0.02
    ts = np.arange(0.0, seconds, dt)
    yaw = np.array([_true_yaw(t) for t in ts])
    speed = 0.4
    x = np.cumsum(speed * np.cos(yaw) * dt)
    y = np.cumsum(speed * np.sin(yaw) * dt)
    # Odometry: the same motion, turns and distance scaled, in its own frame.
    rate = np.diff(yaw, prepend=yaw[0])
    if slip:
        rng = np.random.default_rng(3)
        per_second = 1.0 + slip * rng.standard_normal(int(seconds) + 1)
        rate = rate * per_second[(ts // 1.0).astype(int)]
    oyaw = TURN_SCALE * np.cumsum(rate)
    step = np.hypot(np.diff(x, prepend=0.0), np.diff(y, prepend=0.0)) * DIST_SCALE
    ox = np.cumsum(step * np.cos(oyaw))
    oy = np.cumsum(step * np.sin(oyaw))

    def raw_at(t: float):
        if not (ts[0] <= t <= ts[-1]):
            return None
        return conv.Pose2D(
            float(np.interp(t, ts, ox)),
            float(np.interp(t, ts, oy)),
            float(np.interp(t, ts, oyaw)),
        )

    calibrator = TimingCalibrator()
    # A map frame turned and moved against the true one: only differences count.
    frame = conv.Pose2D(3.0, -2.0, 0.7)
    for stamp in np.arange(1.0, seconds - 0.5, 0.3):
        taken = stamp - delay
        truth = conv.Pose2D(
            float(np.interp(taken, ts, x)),
            float(np.interp(taken, ts, y)),
            float(np.interp(taken, ts, yaw)),
        )
        calibrator.add(float(stamp), conv.compose_poses(frame, truth), share, raw_at)
    return calibrator.estimate()


def test_learns_the_delay_and_both_odometry_scales():
    est = _drive(240.0)
    assert est.confident
    assert abs(est.delay_s - DELAY_S) < 0.01, est
    assert abs(est.turn_scale - TURN_SCALE) < 0.005, est
    assert abs(est.dist_scale - DIST_SCALE) < 0.01, est
    # What the engine applies: the inverse of the odometry's error.
    assert abs(est.turn_correction * TURN_SCALE - 1.0) < 0.005
    assert abs(est.applied_delay_s - est.delay_s) < 1e-12


def test_a_scan_on_time_learns_no_delay():
    est = _drive(240.0, delay=0.0)
    assert est.confident
    assert est.delay_s < 0.01, est


def test_nothing_is_used_before_two_full_turns():
    est = _drive(8.0)
    assert not est.confident
    assert est.applied_delay_s == 0.0
    assert est.turn_correction == 1.0 and est.dist_correction == 1.0


def test_fits_that_do_not_sit_on_the_walls_are_not_learned_from():
    est = _drive(240.0, share=0.5)
    assert est.pairs == 0 and not est.confident


def test_an_implausible_answer_is_not_used():
    # Odometry that turns twice as far as the robot: a broken sensor or a
    # wrong mount, not a calibration to apply.
    calibrator = TimingCalibrator()
    hist = {}

    def raw_at(t):
        return hist.get(round(t, 3))

    for k in range(2000):
        t = round(0.3 * k, 3)
        for s in cal.SHIFTS_S:
            hist[round(t - s, 3)] = conv.Pose2D(0.0, 0.0, 2.0 * 0.4 * (t - s))
    for k in range(1, 2000):
        t = round(0.3 * k, 3)
        calibrator.add(t, conv.Pose2D(0.0, 0.0, 0.4 * t), 0.9, raw_at)
    est = calibrator.estimate()
    assert est.turn_scale > 1.25
    assert not est.confident


def test_what_was_learned_is_kept_for_the_next_start(tmp_path):
    est = _drive(240.0)
    cal.save(tmp_path, est)
    again = cal.load(tmp_path)
    assert again == est
    assert cal.load(tmp_path / "nowhere") is None


def test_odometry_that_only_needs_scaling_keeps_the_default_radius():
    est = _drive(240.0)
    assert est.drift_windows >= 30
    assert est.drift_scale == 1.0


def test_wheels_that_slip_in_turns_widen_the_radius():
    est = _drive(240.0, slip=0.4)
    assert est.confident
    assert est.drift_windows >= 30
    assert est.drift_scale > 1.5, est
    assert est.applied_drift_scale == est.drift_scale
