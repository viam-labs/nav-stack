"""Holding the heading of a parked robot and learning its gyro's zero.

G2-Genie (2026-12-07), parked for 70 s: the chassis gyro averaged +0.068 deg/s
while AgiBot's wheel odometry held its heading exactly, and builtin SLAM's
heading crept about 2 degrees a minute until a scan match snapped it back.
Scans drawn during the creep thickened the walls into swirls around the robot.
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

from src.config import SlamConfig
from src.odom.source import TypedMovementSensorOdom, TypedOdomConfig
from src.odom.still_gyro import StillGyro

BIAS_DEG_S = 0.068  # G2-Genie's chassis gyro, parked
HZ = 20.0  # the background odometry sampler's default rate


def _heading_deg(gyro: StillGyro, steps, t0: float = 0.0) -> tuple[float, float]:
    """Integrate (rate deg/s, wheel speed m/s, seconds) steps; return (heading, t)."""
    heading = 0.0
    t = t0
    for rate_deg_s, speed, seconds in steps:
        for _ in range(int(round(seconds * HZ))):
            t += 1.0 / HZ
            out = gyro.correct(math.radians(rate_deg_s), 0.0, speed, t)
            heading += math.degrees(out) / HZ
    return heading, t


def test_a_parked_robot_keeps_its_heading_and_learns_the_bias():
    gyro = StillGyro()
    heading, _ = _heading_deg(gyro, [(BIAS_DEG_S, 0.0, 60.0)])
    # Raw, a minute of +0.068 deg/s is 4.1 degrees; held, only the half second
    # of settling turns (0.03 degrees).
    assert heading == pytest.approx(0.0, abs=0.05)
    assert math.degrees(gyro.bias) == pytest.approx(BIAS_DEG_S, rel=0.05)
    assert gyro.still is True
    assert gyro.debug()["held_deg"] == pytest.approx(BIAS_DEG_S * 59.5, rel=0.02)


def test_a_spin_in_place_is_not_held_and_loses_the_bias():
    """No wheel speed while spinning: the gyro itself says it is a turn."""
    gyro = StillGyro()
    parked, t = _heading_deg(gyro, [(BIAS_DEG_S, 0.0, 60.0)])
    # A 90 degree spin, 36 deg/s for 2.5 s (whole 20 Hz readings), reads 36 + bias.
    spin, t = _heading_deg(gyro, [(36.0 + BIAS_DEG_S, 0.0, 2.5)], t)
    after, _ = _heading_deg(gyro, [(BIAS_DEG_S, 0.0, 60.0)], t)
    assert gyro.still is True
    assert parked + spin + after == pytest.approx(90.0, abs=0.4)


def test_driving_straight_takes_the_bias_off():
    gyro = StillGyro()
    _, t = _heading_deg(gyro, [(BIAS_DEG_S, 0.0, 60.0)])
    driving, _ = _heading_deg(gyro, [(BIAS_DEG_S, 0.3, 30.0)], t)
    assert gyro.still is False
    assert driving == pytest.approx(0.0, abs=0.1)  # raw: 2 degrees


def test_a_short_pause_inside_a_turn_is_not_a_stop():
    gyro = StillGyro()
    # 1 s turning, 0.3 s at a near-zero rate, 1 s turning.
    heading, _ = _heading_deg(
        gyro, [(30.0, 0.0, 1.0), (0.5, 0.0, 0.3), (30.0, 0.0, 1.0)]
    )
    assert heading == pytest.approx(60.15, abs=0.2)
    assert gyro.bias == 0.0


def test_a_slow_push_never_becomes_a_large_bias():
    """1.5 deg/s while parked is under the turn threshold, but not a bias."""
    gyro = StillGyro()
    _heading_deg(gyro, [(1.5, 0.0, 120.0)])
    assert math.degrees(gyro.bias) == pytest.approx(1.0)


class _Sensor:
    """A movement sensor that reports wheel speed and a turn rate."""

    def __init__(self):
        self.av_deg_s = BIAS_DEG_S
        self.lv_m_s = 0.0

    async def get_properties(self):
        return SimpleNamespace(
            linear_velocity_supported=True,
            angular_velocity_supported=True,
            linear_acceleration_supported=False,
            orientation_supported=False,
            compass_heading_supported=False,
            position_supported=False,
        )

    async def get_angular_velocity(self):
        return SimpleNamespace(x=0.0, y=0.0, z=self.av_deg_s)

    async def get_linear_velocity(self):
        return SimpleNamespace(x=0.0, y=self.lv_m_s, z=0.0)


def _reader(still: bool):
    clock = {"t": 100.0}
    sensor = _Sensor()
    reader = TypedMovementSensorOdom(
        sensor,
        TypedOdomConfig(velocity_convention="viam", still_gyro=still),
        clock=lambda: clock["t"],
    )
    return reader, sensor, clock


def _run(reader, clock, seconds: float):
    reading = None
    for _ in range(int(round(seconds * HZ))):
        clock["t"] += 1.0 / HZ
        reading = asyncio.run(reader.read())
    return reading


def test_the_reader_holds_a_parked_robot_and_reports_the_zero():
    reader, _, clock = _reader(still=True)
    reading = _run(reader, clock, 60.0)
    assert math.degrees(reading.pose.theta) == pytest.approx(0.0, abs=0.05)
    gyro = reader.debug_dict()["gyro"]
    assert gyro["still"] is True
    assert gyro["bias_deg_s"] == pytest.approx(BIAS_DEG_S, rel=0.05)

    off, _, clock = _reader(still=False)
    reading = _run(off, clock, 60.0)
    assert math.degrees(reading.pose.theta) == pytest.approx(
        BIAS_DEG_S * 60.0, rel=0.02
    )
    assert off.debug_dict()["gyro"] is None


def test_the_reader_still_turns_and_drives():
    reader, sensor, clock = _reader(still=True)
    _run(reader, clock, 30.0)
    sensor.av_deg_s = 36.0 + BIAS_DEG_S
    _run(reader, clock, 2.5)
    sensor.av_deg_s = BIAS_DEG_S
    sensor.lv_m_s = 0.3
    reading = _run(reader, clock, 2.0)
    assert math.degrees(reading.pose.theta) == pytest.approx(90.0, abs=0.4)
    # Facing +y after the turn, 0.6 m forward.
    assert reading.pose.y == pytest.approx(0.6, abs=0.02)


def test_config_turns_it_off():
    assert SlamConfig.from_dict({"base": "b", "lidar": "f"}).gyro_still_bias is True
    cfg = SlamConfig.from_dict({"base": "b", "lidar": "f", "gyro_still_bias": False})
    assert cfg.gyro_still_bias is False
