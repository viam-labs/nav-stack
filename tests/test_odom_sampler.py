"""The background odometry sampler (``odom_sample_hz``).

On G2-Genie (2026-12-07) builtin SLAM ticked at 4.4 Hz instead of 10 with two
Livox clouds on a busy computer, and read the movement sensor once per tick,
0.2-0.6 s apart. The robot turned at 35 deg/s. A turn reversal (+35 to -35
deg/s) inside one such gap came back as a 39 degree step that SLAM refused as
an odometry jump, and the heading stayed wrong; walls drawn after it doubled.

The sampler reads the sensor at a steady rate apart from the tick and sums the
gyro between real readings, so a slow tick no longer stretches one reading
across the whole gap.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time

import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.slam_builtin.io_sensors import BuiltinSensors

from .test_paint_fit_heights import _engine

TURN = math.radians(35.0)  # rad/s, as on G2-Genie


def _sensors(loop, reader, *, hz: float = 50.0) -> BuiltinSensors:
    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidar": "f",
            "movement_sensor": "imu",
            "odom_sample_hz": hz,
        }
    )
    return BuiltinSensors(
        cfg=cfg,
        cameras={},
        movement_sensor=object(),
        heading_sensor=None,
        shm_lidar=None,
        loop=loop,
        odom_reader=reader,
    )


def _closed_loop():
    loop = asyncio.new_event_loop()
    loop.close()
    return loop


def test_config_default_and_limits():
    assert SlamConfig.from_dict({"base": "b", "lidar": "f"}).odom_sample_hz == 20.0
    cfg = SlamConfig.from_dict({"base": "b", "lidar": "f", "odom_sample_hz": 0})
    assert cfg.odom_sample_hz == 0.0
    with pytest.raises(ValueError, match="odom_sample_hz"):
        SlamConfig.from_dict({"base": "b", "lidar": "f", "odom_sample_hz": 500})


def test_a_turn_reversal_between_two_slow_ticks_sums_to_what_the_body_did():
    """+35 deg/s for 0.3 s then -35 deg/s for 0.3 s: back where it started."""
    sensors = _sensors(_closed_loop(), reader=None)  # the loop never runs here
    t = 0.0
    while t < 0.6 + 1e-9:
        rate = TURN if t < 0.3 - 1e-9 else -TURN
        sensors._record_sample(conv.OdomReading(0.0, 0.0, rate), 100.0 + t)  # noqa: SLF001
        t += 0.02
    got = sensors._take_sample()  # noqa: SLF001
    assert got is not None
    # The sum is the turn: up 10.5 degrees and back, within one 20 ms reading
    # (0.7 degrees at 35 deg/s). Reading once per tick, the last rate times
    # the half-second gap, would have said -17.5.
    assert math.degrees(got.yaw_integrated) == pytest.approx(0.0, abs=0.75)
    # Nothing new since: the tick gets no sample rather than the same one again.
    assert sensors._take_sample() is None  # noqa: SLF001


def test_a_long_gap_between_readings_is_integrated_but_capped():
    sensors = _sensors(_closed_loop(), reader=None)
    sensors._record_sample(conv.OdomReading(0.0, 0.0, TURN), 10.0)  # noqa: SLF001
    sensors._record_sample(conv.OdomReading(0.0, 0.0, TURN), 11.0)  # noqa: SLF001
    assert math.degrees(sensors._take_sample().yaw_integrated) == pytest.approx(35.0)  # noqa: SLF001
    # A reader stuck for 10 s says nothing about the inside of the gap: 3 s at most.
    sensors._record_sample(conv.OdomReading(0.0, 0.0, TURN), 21.0)  # noqa: SLF001
    got = sensors._take_sample()  # noqa: SLF001
    assert math.degrees(got.yaw_integrated) == pytest.approx(35.0 + 105.0)
    assert sensors.odom_status()["sampler"]["max_gap_s"] == pytest.approx(10.0)


def test_the_sampler_reads_on_its_own_and_the_tick_never_waits():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    calls = {"n": 0}

    class Reader:
        async def read(self):
            calls["n"] += 1
            return conv.OdomReading(0.0, 0.0, TURN)

    sensors = _sensors(loop, Reader(), hz=50.0)
    try:
        t0 = time.monotonic()
        sensors.get_odom()  # starts the sampler; returns at once
        assert time.monotonic() - t0 < 0.05
        time.sleep(0.5)
        got = sensors.get_odom()
        assert got is not None and got.yaw_integrated is not None
        # About 25 readings in half a second, however rarely the tick asks.
        assert calls["n"] >= 10
        status = sensors.odom_status()
        assert status["sampler"]["running"] is True
        assert status["reads"] == calls["n"] or status["reads"] >= 10
        assert status["source"] == "wheels"

        sensors.close()
        time.sleep(0.1)
        stopped_at = calls["n"]
        time.sleep(0.2)
        assert calls["n"] == stopped_at
        assert sensors.odom_status()["sampler"]["running"] is False
    finally:
        sensors.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_a_failing_read_is_counted_and_sampling_goes_on():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    calls = {"n": 0}

    class Reader:
        async def read(self):
            calls["n"] += 1
            if calls["n"] % 2:
                raise RuntimeError("imu busy")
            return conv.OdomReading(0.0, 0.0, 0.0)

    sensors = _sensors(loop, Reader(), hz=50.0)
    try:
        sensors.get_odom()
        time.sleep(0.3)
        status = sensors.odom_status()
        assert status["failures"] >= 3
        assert status["reads"] >= 3
    finally:
        sensors.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


# --- the engine --------------------------------------------------------------


def _twist(rate: float, yaw: float | None) -> conv.OdomReading:
    return conv.OdomReading(0.0, 0.0, rate, yaw_integrated=yaw)


def _turn_after(engine, first, then, gap_s: float) -> float:
    with engine._lock:  # noqa: SLF001
        engine._pose = engine._predict(first, 100.0)  # noqa: SLF001
        start = engine._pose.theta  # noqa: SLF001
        engine._pose = engine._predict(then, 100.0 + gap_s)  # noqa: SLF001
        return math.degrees(conv.normalize_angle(engine._pose.theta - start))  # noqa: SLF001


def test_without_a_pose_the_engine_turns_by_the_sampled_sum(tmp_path):
    """A 1.2 s tick that ended standing still: the gyro sum has the 40 degrees."""
    engine = _engine(tmp_path)
    turned = _turn_after(
        engine, _twist(TURN, 0.0), _twist(0.0, math.radians(40.0)), gap_s=1.2
    )
    assert turned == pytest.approx(40.0, abs=0.1)
    # Unsampled, the same tick multiplies the last rate (0) by the gap.
    engine = _engine(tmp_path)
    assert _turn_after(engine, _twist(TURN, None), _twist(0.0, None), gap_s=1.2) == (
        pytest.approx(0.0, abs=0.1)
    )


def _posed(heading_deg: float, rate: float, yaw_deg: float | None) -> conv.OdomReading:
    heading = math.radians(heading_deg)
    return conv.OdomReading(
        0.0,
        0.3,
        rate,
        pose=conv.Pose2D(0.0, 0.0, heading),
        yaw_integrated=None if yaw_deg is None else math.radians(yaw_deg),
    )


def test_a_reversal_the_gyro_measured_is_kept(tmp_path):
    """The G2 case: +35 then -35 deg/s, 39 degrees between two slow ticks.

    The rates either side say little; the sampled gyro says 39 degrees.
    """
    engine = _engine(tmp_path)
    turned = _turn_after(
        engine, _posed(0.0, TURN, 0.0), _posed(-39.0, -TURN, -39.0), gap_s=0.25
    )
    assert turned == pytest.approx(-39.0, abs=0.5)
    # Without the sampler the same step is refused as a jump.
    engine = _engine(tmp_path)
    said = []
    engine._log = said.append  # noqa: SLF001
    turned = _turn_after(
        engine, _posed(0.0, TURN, None), _posed(-39.0, -TURN, None), gap_s=0.25
    )
    assert turned == pytest.approx(0.0, abs=0.5)
    assert any("rejected odom jump" in line for line in said)


def test_a_step_the_gyro_did_not_see_is_still_refused(tmp_path):
    """An odometry pose that resets while parked: the gyro sum stays at zero."""
    engine = _engine(tmp_path)
    said = []
    engine._log = said.append  # noqa: SLF001
    turned = _turn_after(
        engine, _posed(0.0, 0.0, 0.0), _posed(-91.0, 0.0, 0.0), gap_s=2.8
    )
    assert turned == pytest.approx(0.0, abs=0.5)
    assert any("rejected odom jump" in line for line in said)


# --- the heading sensor ------------------------------------------------------


class _SlowHeading:
    """A heading sensor whose every call takes a while (TF lookups on G2-Genie)."""

    def __init__(self, yaw_deg: float, delay_s: float = 0.2):
        self.yaw_deg = yaw_deg
        self.delay_s = delay_s
        self.calls = 0
        self.property_calls = 0

    async def _wait(self):
        self.calls += 1
        await asyncio.sleep(self.delay_s)

    async def get_properties(self):
        from types import SimpleNamespace

        self.property_calls += 1
        await self._wait()
        return SimpleNamespace(
            orientation_supported=True, compass_heading_supported=False
        )

    async def get_orientation(self):
        from types import SimpleNamespace

        await self._wait()
        return SimpleNamespace(o_x=0.0, o_y=0.0, o_z=1.0, theta=self.yaw_deg)

    async def get_readings(self):
        await self._wait()
        return {}

    async def get_angular_velocity(self):
        from types import SimpleNamespace

        await self._wait()
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)


def test_the_sampler_reads_the_heading_and_the_tick_never_waits_for_it():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    class Reader:
        async def read(self):
            return conv.OdomReading(0.0, 0.1, 0.0, pose=conv.Pose2D(0.0, 0.0, 0.0))

    heading = _SlowHeading(-41.198)
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "f", "movement_sensor": "imu", "heading_sensor": "imu"}
    )
    sensors = BuiltinSensors(
        cfg=cfg,
        cameras={},
        movement_sensor=object(),
        heading_sensor=heading,
        shm_lidar=None,
        loop=loop,
        odom_reader=Reader(),
    )

    def _no_blocking_call(*_args, **_kwargs):
        raise AssertionError("the tick waited on the module loop")

    sensors._run = _no_blocking_call  # noqa: SLF001
    try:
        slowest = 0.0
        got = None
        deadline = time.monotonic() + 3.0
        while got is None and time.monotonic() < deadline:
            t0 = time.monotonic()
            got = sensors.get_odom()
            slowest = max(slowest, time.monotonic() - t0)
            time.sleep(0.05)
        assert got is not None
        # Four 0.2 s calls per heading read; the tick still returns at once.
        assert slowest < 0.05
        assert math.degrees(got.heading_rad) == pytest.approx(-41.198, abs=1e-3)
        assert math.degrees(got.pose.theta) == pytest.approx(-41.198, abs=1e-3)
        assert got.yaw_integrated is not None
        status = sensors.odom_status()["sampler"]
        assert status["reads_heading"] is True
        assert status["heading_failures"] == 0

        # Turn rate, orientation and readings are asked at the same time, with
        # the wheels, and the properties only once: a sample takes one 0.2 s
        # call, not four in a row (G2-Genie had dropped from 20 Hz to 8).
        before = status["samples"]
        time.sleep(1.5)
        after = sensors.odom_status()["sampler"]["samples"]
        assert after - before >= 5
        assert heading.property_calls == 1
    finally:
        sensors.close()
        time.sleep(0.1)  # let the cancelled sampler unwind before the loop stops
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_merging_a_heading_keeps_the_sampled_yaw():
    reading = conv.OdomReading(
        0.0, 0.2, 0.1, pose=conv.Pose2D(1.0, 2.0, 0.0), ax=0.3, yaw_integrated=0.5
    )
    merged = conv.merge_odom_heading(reading, 1.0)
    assert merged.heading_rad == 1.0
    assert merged.pose == conv.Pose2D(1.0, 2.0, 1.0)
    assert merged.yaw_integrated == 0.5
    assert merged.ax == 0.3
