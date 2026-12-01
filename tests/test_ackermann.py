"""Ackermann (car-like, no turn in place) support."""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import ACKERMANN, NavConfig
from src.nav.control.supervisor import NavSupervisor
from src.nav.io.viam_io import ViamWorldIO
from src.nav.motion import base_envelope as env
from src.nav.motion.simple_motion import DriveCommand

ACK = {"kinematics": "ackermann", "min_turning_radius_m": 0.8}


def _nav(**extra):
    return NavConfig.from_dict({"slam_service": "slam", "base": "b", **extra})


def test_ackermann_config_keeps_radius():
    cfg = _nav(**ACK)
    assert cfg.kinematics == ACKERMANN
    assert cfg.min_turning_radius_m == 0.8


@pytest.mark.parametrize("radius", [None, 0, -1.0])
def test_ackermann_without_radius_is_rejected(radius):
    with pytest.raises(ValueError, match="min_turning_radius_m"):
        _nav(kinematics="ackermann", min_turning_radius_m=radius)


def test_radius_is_ignored_for_differential():
    assert _nav(min_turning_radius_m=0.8).min_turning_radius_m is None


R = 0.8


def test_limit_to_turn_radius_never_spins_or_strafes():
    rng = random.Random(0)
    for _ in range(5000):
        vx, vy, vt = rng.uniform(-0.5, 0.5), rng.uniform(-0.2, 0.2), rng.uniform(-2, 2)
        for fn in (env.limit_to_turn_radius, env.sanitize_base_cmd):
            ox, oy, ot = fn(vx, vy, vt, min_turn_radius_m=R)
            assert oy == 0.0
            assert ox != 0.0 or ot == 0.0
            assert abs(ot) <= abs(ox) / R + 1e-9


def test_slow_arc_keeps_its_curvature():
    # 0.06 m/s on R=0.8 is 0.075 rad/s: under the diff-drive yaw deadband,
    # which would have driven this arc straight.
    vx, _, vt = env.sanitize_base_cmd(0.06, 0.0, 0.075, min_turn_radius_m=R)
    assert vx == 0.06 and abs(vt - 0.075) < 1e-12


def test_reverse_arc_keeps_its_sign():
    vx, _, vt = env.sanitize_base_cmd(-0.2, 0.0, -0.9, min_turn_radius_m=R)
    assert vx == -0.2 and abs(vt + 0.25) < 1e-12


def test_limit_to_turn_radius_is_identity_without_radius():
    assert env.limit_to_turn_radius(0.01, 0.3, 2.0, min_turn_radius_m=None) == (
        0.01,
        0.3,
        2.0,
    )


def test_keep_arc_inside_envelope_clamps_by_radius():
    assert env.keep_arc_inside_envelope(0.1, 1.0, min_turn_radius_m=R) == (0.1, 0.125)
    assert env.keep_arc_inside_envelope(-0.1, 1.0, min_turn_radius_m=R) == (
        -0.1,
        0.125,
    )


def test_lift_sub_deadband_never_spins_with_radius():
    blocked_arc = DriveCommand(0.13, 0.0, 0.0325, False)
    out = env.lift_sub_deadband(
        blocked_arc, forward_clearance_m=0.36, body_length_m=0.72, min_turn_radius_m=R
    )
    assert out == blocked_arc  # yaw survives the sanitizer; no spin substitute
    tiny_yaw = env.lift_sub_deadband(
        DriveCommand(0.0, 0.0, 0.03, False), min_turn_radius_m=R
    )
    assert tiny_yaw == DriveCommand(0.0, 0.0, 0.0, False)
    tiny_rev = env.lift_sub_deadband(
        DriveCommand(-0.03, 0.0, 0.0, False), min_turn_radius_m=R
    )
    assert tiny_rev.vx <= -0.10 and tiny_rev.vtheta == 0.0


@pytest.mark.asyncio
async def test_viam_world_io_never_sends_a_spin_with_radius():
    loop = asyncio.get_event_loop()
    base = MagicMock()
    base.name = "car"
    base.set_velocity = AsyncMock()
    slam = MagicMock(spec=["get_position", "do_command"])
    slam.get_position = AsyncMock(
        return_value=SimpleNamespace(
            x=0.0, y=0.0, z=0.0, o_x=0.0, o_y=0.0, o_z=1.0, theta=0.0
        )
    )
    world = ViamWorldIO(
        slam=slam,
        base=base,
        loop=loop,
        cameras={},
        lidars=[],
        base_velocity_convention="viam",
        min_turn_radius_m=R,
    )
    await asyncio.to_thread(world.set_velocity, 0.0, 0.0, 0.6)
    angular = base.set_velocity.await_args.kwargs["angular"]
    assert angular.z == 0.0


def test_ackermann_requires_the_footprint_guard():
    with pytest.raises(ValueError, match="footprint guard"):
        NavSupervisor(MagicMock(), _nav(**ACK), footprint_guard=False)


def test_supervisor_passes_radius_to_guard_and_follower():
    sup = NavSupervisor(
        MagicMock(),
        _nav(**ACK, footprint_length_m=0.72, footprint_width_m=0.59),
        nav_loc_refine_on_disagree=False,
    )
    assert sup._guard.cfg.min_turn_radius_m == R
    assert sup._follower.ackermann is True
    assert sup._follower.min_turn_radius_m == R
    # Body-center pivot: padding grows by d²/2R with d = length / 4.
    plain = NavSupervisor(
        MagicMock(),
        _nav(footprint_length_m=0.72, footprint_width_m=0.59),
        nav_loc_refine_on_disagree=False,
    )
    d = 0.72 / 4.0
    assert (
        abs(sup._guard.cfg.padding_m - plain._guard.cfg.padding_m - d * d / (2 * R))
        < 1e-9
    )
