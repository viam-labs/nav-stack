"""The robot's lean from an IMU's accelerometer and gyro (``lean_sensor``).

Leveling 3D clouds needs the roll and pitch of the frame the clouds are placed
in. A movement sensor's orientation can be the wrong body's: on an AgiBot X2
(2026-12-14) the torso IMU, which the leg odometry also reports, read 3.1
degrees of lean while the floor in the chest lidar's cloud was tilted 4.8;
the lidar's own IMU read 4.85. Leveled by the torso, the floor 4-8 m ahead
sat at 0.19 m, in the mapping band; leveled by the lidar's IMU, at 0.05 m.

That IMU reports no orientation, so its lean is gravity's direction: the gyro
carries it from reading to reading and the accelerometer pulls it back over
about ``TAU_S``, so walking's jolts do not tip it.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

# The accelerometer corrects the gyro over about this long.
TAU_S = 1.0
# A reading this far from 1 g is mostly the body's own acceleration.
_G = 9.80665
_TRUST_G = (0.8 * _G, 1.2 * _G)
# Readings further apart than this start over from the accelerometer.
_RESTART_S = 1.0


class GravityTilt:
    """Roll and pitch of ``base_link`` from an IMU mounted at ``rotation``.

    ``rotation`` turns the IMU's axes into ``base_link``'s (X forward, Y left,
    Z up), as the frame system places it (``viam_frames``). The roll and pitch
    returned level ``base_link`` the way ``conv.level_points`` takes them.
    """

    def __init__(self, rotation: np.ndarray, tau_s: float = TAU_S):
        self._rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
        self._tau = float(tau_s)
        self._up: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    def set_rotation(self, rotation: np.ndarray) -> None:
        """The IMU's axes in base_link (the frame system may fill them in later)."""
        self._rotation = np.asarray(rotation, dtype=float).reshape(3, 3)

    def update(
        self,
        accel: Sequence[float],
        gyro_rad_s: Optional[Sequence[float]],
        t: float,
    ) -> Optional[Tuple[float, float]]:
        """Take one reading: specific force (m/s^2) and turn rate (rad/s), IMU axes."""
        a = np.asarray(accel, dtype=float)
        norm = float(np.linalg.norm(a))
        trusted = _TRUST_G[0] <= norm <= _TRUST_G[1]
        dt = None if self._t is None else t - self._t
        self._t = t
        if self._up is None or dt is None or not 0.0 <= dt <= _RESTART_S:
            if not trusted:
                self._up = None
                return None
            self._up = a / norm
            return self.lean()
        up = self._up
        if gyro_rad_s is not None:
            w = np.asarray(gyro_rad_s, dtype=float)
            # A fixed direction seen from a body turning at w turns by -w.
            up = up - np.cross(w, up) * dt
            up = up / np.linalg.norm(up)
        if trusted:
            k = dt / (self._tau + dt)
            up = (1.0 - k) * up + k * (a / norm)
            up = up / np.linalg.norm(up)
        self._up = up
        return self.lean()

    def lean(self) -> Optional[Tuple[float, float]]:
        """``(roll, pitch)`` in radians, or None before a usable reading."""
        if self._up is None:
            return None
        return lean_from_up(self._rotation @ self._up)


def lean_from_up(up_base: Sequence[float]) -> Tuple[float, float]:
    """The ``(roll, pitch)`` that ``conv.level_points`` turns ``up_base`` straight up by."""
    ux, uy, uz = (float(v) for v in up_base)
    roll = math.atan2(uy, uz)
    pitch = math.atan2(-ux, math.hypot(uy, uz))
    return roll, pitch
