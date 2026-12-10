"""Nav stops the base when its control loop goes quiet while the robot moves.

A Viam base keeps the last SetVelocity until told otherwise. On G2-Genie
(2026-12-09) one control tick ran a 28 s maneuver search and the base kept
turning at 34 deg/s the whole time.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import NavConfig
from src.nav.control.tick_output import send_tick_velocity
from src.nav.io.viam_io import ViamWorldIO


def _world(loop, timeout_s, logs=None):
    base = MagicMock()
    base.set_velocity = AsyncMock()
    world = ViamWorldIO(
        slam=MagicMock(),
        base=base,
        loop=loop,
        cmd_timeout_s=timeout_s,
        logger=(logs.append if logs is not None else None),
    )
    return world, base


def _sent(base):
    """Each SetVelocity as (linear y mm/s, angular z deg/s)."""
    return [
        (round(c.kwargs["linear"].y, 3), round(c.kwargs["angular"].z, 3))
        for c in base.set_velocity.await_args_list
    ]


@pytest.mark.asyncio
async def test_a_quiet_control_loop_gets_the_base_stopped():
    logs: list = []
    world, base = _world(asyncio.get_running_loop(), 0.2, logs)
    await asyncio.to_thread(world.set_velocity, 0.0, 0.0, -0.6)
    await asyncio.sleep(0.6)
    sent = _sent(base)
    assert sent[0][1] == pytest.approx(-34.377, abs=0.01)
    assert sent[-1] == (0.0, 0.0)
    assert world.drive_stats()["watchdog_stops"] == 1
    assert any("sent no command" in m and "-34 deg/s" in m for m in logs)


@pytest.mark.asyncio
async def test_a_loop_that_keeps_sending_is_left_alone():
    world, base = _world(asyncio.get_running_loop(), 0.2)
    for _ in range(10):
        await asyncio.to_thread(world.set_velocity, 0.2, 0.0, 0.0)
        await asyncio.sleep(0.08)
    assert world.drive_stats()["watchdog_stops"] == 0
    assert all(s == (200.0, 0.0) for s in _sent(base))


@pytest.mark.asyncio
async def test_the_same_command_after_a_watchdog_stop_is_sent_again():
    world, base = _world(asyncio.get_running_loop(), 0.2)
    await asyncio.to_thread(world.set_velocity, 0.2, 0.0, 0.0)
    await asyncio.sleep(0.5)
    assert _sent(base)[-1] == (0.0, 0.0)
    # Within the 0.2 s refresh window an identical twist is normally skipped.
    await asyncio.to_thread(world.set_velocity, 0.2, 0.0, 0.0)
    assert _sent(base)[-1] == (200.0, 0.0)


@pytest.mark.asyncio
async def test_no_watchdog_after_a_stop_or_when_turned_off():
    world, base = _world(asyncio.get_running_loop(), 0.2)
    await asyncio.to_thread(world.set_velocity, 0.2, 0.0, 0.0)
    await asyncio.to_thread(world.stop)
    await asyncio.sleep(0.5)
    assert world.drive_stats()["watchdog_stops"] == 0
    assert _sent(base) == [(200.0, 0.0), (0.0, 0.0)]

    off, base_off = _world(asyncio.get_running_loop(), 0.0)
    await asyncio.to_thread(off.set_velocity, 0.2, 0.0, 0.0)
    await asyncio.sleep(0.5)
    assert off.drive_stats()["watchdog_stops"] == 0
    assert _sent(base_off) == [(200.0, 0.0)]


def test_cmd_vel_timeout_config():
    base = {"slam_service": "slam", "base": "base"}
    assert NavConfig.from_dict(base).cmd_vel_timeout == 1.0
    assert NavConfig.from_dict({**base, "cmd_vel_timeout": 0}).cmd_vel_timeout == 0.0
    assert NavConfig.from_dict({**base, "cmd_vel_timeout": 1.5}).cmd_vel_timeout == 1.5
    with pytest.raises(ValueError, match="cmd_vel_timeout"):
        NavConfig.from_dict({**base, "cmd_vel_timeout": -1})


def test_a_tick_canceled_while_it_computed_sends_nothing():
    # Live G2 (21:55:48-54): the cancel stopped the base, then the tick that
    # was still searching sent 0.12 m/s forward until the next tick.
    cancel = threading.Event()
    cancel.set()
    world = MagicMock()
    nav = SimpleNamespace(_cancel=cancel, _world=world)
    tick = SimpleNamespace(cmd=SimpleNamespace(vx=0.12, vy=0.0, vtheta=0.0))
    assert send_tick_velocity(nav, SimpleNamespace(), tick, tick_started=0.0) is True
    world.set_velocity.assert_not_called()
