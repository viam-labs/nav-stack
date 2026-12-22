"""A gyro's zero, learned while the wheels say the robot is not moving.

A MEMS gyro reads a small turn rate when nothing turns. Integrated, that bias
turns the heading of a parked robot: on G2-Genie (2026-12-07) the chassis
gyro read +0.068 deg/s on average while AgiBot's own wheel odometry held its
heading exactly, and builtin SLAM's heading crept about 2 degrees a minute
until a scan match snapped it back. Every scan drawn during that creep landed
a little more rotated: thick, swirly walls around wherever the robot stood.

When the wheels report no speed and the gyro shows no real turn, this holds
the heading (turn rate 0) and learns the gyro's zero from what it reads. When
the robot moves, the learned zero is subtracted. Only sensors that report a
linear velocity use it: without wheel speed there is no evidence that the
robot is still, and a slow real turn must not be taken for bias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class StillGyroConfig:
    # Wheel speed at or below this (m/s) is not moving.
    speed_m_s: float = 0.01
    # A turn rate this far from the learned zero is a real turn (rad/s). A
    # spin in place has no wheel speed, so the gyro itself must say "still".
    turn_rad_s: float = math.radians(2.0)
    # Still this long before holding: a pause inside a turn is not a stop.
    settle_s: float = 0.5
    # How fast the zero follows the resting reading (time constant, s).
    tau_s: float = 10.0
    # Never learn a zero larger than this (rad/s): beyond it the robot is
    # being turned (pushed by hand, a slow motor creep), not reading bias.
    max_bias_rad_s: float = math.radians(1.0)
    # Readings further apart than this restart the settle (s).
    max_gap_s: float = 1.0


class StillGyro:
    """Correct one gyro rate per reading: ``correct(vtheta, vx, vy, now)``."""

    def __init__(self, cfg: Optional[StillGyroConfig] = None):
        self.cfg = cfg or StillGyroConfig()
        self.bias = 0.0
        self.still = False
        self._still_since: Optional[float] = None
        self._last_t: Optional[float] = None
        # Raw gyro yaw left out of the heading while held (diagnostics).
        self.held_rad = 0.0

    def correct(self, vtheta: float, vx: float, vy: float, now: float) -> float:
        cfg = self.cfg
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now
        if dt > cfg.max_gap_s:
            self._still_since = None
        moving = (
            math.hypot(vx, vy) > cfg.speed_m_s
            or abs(vtheta - self.bias) > cfg.turn_rad_s
        )
        if moving:
            self._still_since = None
            self.still = False
            return vtheta - self.bias
        if self._still_since is None:
            self._still_since = now
        if now - self._still_since < cfg.settle_s:
            self.still = False
            return vtheta - self.bias
        self.still = True
        if dt > 0.0:
            gain = 1.0 - math.exp(-min(dt, cfg.max_gap_s) / cfg.tau_s)
            bias = self.bias + gain * (vtheta - self.bias)
            self.bias = max(-cfg.max_bias_rad_s, min(cfg.max_bias_rad_s, bias))
            self.held_rad += vtheta * min(dt, cfg.max_gap_s)
        return 0.0

    def debug(self) -> Dict[str, Any]:
        return {
            "bias_deg_s": round(math.degrees(self.bias), 4),
            "still": self.still,
            "held_deg": round(math.degrees(self.held_rad), 2),
        }
