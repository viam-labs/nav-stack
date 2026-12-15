"""Unit tests for large automatic pose-jump confirmation."""

from __future__ import annotations

import math

from src.geom import conversions as conv
from src.nav.localize.pose_jump_gate import (
    PoseJumpGate,
    should_hold_drive_for_pose_jump,
)


def test_should_hold_drive_for_awaiting_confirm():
    assert should_hold_drive_for_pose_jump({"status": "awaiting_confirm"})
    assert should_hold_drive_for_pose_jump({"status": "nav_hold"})
    assert not should_hold_drive_for_pose_jump({"status": "previous_better"})
    assert not should_hold_drive_for_pose_jump({"status": "corrected"})
    assert not should_hold_drive_for_pose_jump({"status": "ok"})
    assert not should_hold_drive_for_pose_jump({"status": "low_quality"})
    assert not should_hold_drive_for_pose_jump({"status": "refused_large"})
    assert not should_hold_drive_for_pose_jump({"status": "soft_loc_resume"})
    assert not should_hold_drive_for_pose_jump(None)
    assert not should_hold_drive_for_pose_jump("awaiting_confirm")


def test_candidate_beats_previous_requires_margin_on_large_shift():
    from src.nav.localize.pose_jump_gate import candidate_beats_previous

    # 7.7 m false peak with similar/worse score must not win.
    assert not candidate_beats_previous(
        previous_score=0.55,
        candidate_score=0.43,
        shift_m=7.7,
        shift_deg=1.0,
        previous_ray_mae_m=0.4,
        candidate_ray_mae_m=1.4,
    )
    # Clear win at distance still applies.
    assert candidate_beats_previous(
        previous_score=0.2,
        candidate_score=1.2,
        shift_m=2.0,
        shift_deg=5.0,
    )


def test_small_jump_applies_immediately():
    gate = PoseJumpGate(confirm_count=2, large_m=0.75, large_deg=25.0)
    current = conv.Pose2D(0.0, 0.0, 0.0)
    decision = gate.evaluate(current, conv.Pose2D(0.4, 0.0, 0.0))
    assert decision.should_apply is True
    assert decision.status == "apply_small"
    assert decision.large_jump is False


def test_large_jump_needs_two_agreeing_matches():
    gate = PoseJumpGate(confirm_count=2, large_m=0.75, agree_m=0.4)
    current = conv.Pose2D(0.0, 0.0, 0.0)
    cand = conv.Pose2D(1.9, 0.0, math.pi)
    first = gate.evaluate(current, cand)
    assert first.should_apply is False
    assert first.status == "awaiting_confirm"
    assert first.confirm_count == 1
    second = gate.evaluate(current, conv.Pose2D(1.95, 0.05, math.pi))
    assert second.should_apply is True
    assert second.status == "apply_confirmed"


def test_disagreeing_large_jump_resets_confirm():
    gate = PoseJumpGate(confirm_count=2, large_m=0.75, agree_m=0.4)
    current = conv.Pose2D(0.0, 0.0, 0.0)
    gate.evaluate(current, conv.Pose2D(2.0, 0.0, 0.0))
    again = gate.evaluate(current, conv.Pose2D(0.0, 2.0, 0.0))
    assert again.should_apply is False
    assert again.confirm_count == 1


def test_force_bypasses_confirm():
    gate = PoseJumpGate(confirm_count=3, large_m=0.75)
    current = conv.Pose2D(0.0, 0.0, 0.0)
    decision = gate.evaluate(current, conv.Pose2D(3.0, 0.0, 0.0), force=True)
    assert decision.should_apply is True
    assert decision.status == "forced"


def test_stuck_refine_applies_a_small_better_pose():
    from src.nav.localize.pose_jump_gate import stuck_refine_decision

    assert (
        stuck_refine_decision(
            shift_m=0.15,
            shift_deg=4.0,
            score=0.55,
            prior_score=0.20,
            ambiguous=False,
        )
        == "apply"
    )


def test_stuck_refine_refuses_ambiguous_and_hallway_jumps():
    from src.nav.localize.pose_jump_gate import stuck_refine_decision

    assert (
        stuck_refine_decision(
            shift_m=0.15,
            shift_deg=4.0,
            score=0.9,
            prior_score=0.1,
            ambiguous=True,
        )
        == "ambiguous"
    )
    assert (
        stuck_refine_decision(
            shift_m=18.3,
            shift_deg=62.0,
            score=0.65,
            prior_score=0.2,
            ambiguous=False,
        )
        == "shift_too_large"
    )


def test_stuck_refine_refuses_when_pose_already_fits_or_does_not_improve():
    from src.nav.localize.pose_jump_gate import stuck_refine_decision

    assert (
        stuck_refine_decision(
            shift_m=0.02,
            shift_deg=1.0,
            score=0.8,
            prior_score=0.4,
            ambiguous=False,
        )
        == "pose_fits"
    )
    assert (
        stuck_refine_decision(
            shift_m=0.15,
            shift_deg=2.0,
            score=0.42,
            prior_score=0.40,
            ambiguous=False,
        )
        == "does_not_beat_prior"
    )


def _views_gate() -> PoseJumpGate:
    return PoseJumpGate(confirm_count=2, large_m=0.5, large_deg=10.0, views=True)


def _corrected(correction: conv.Pose2D, pose: conv.Pose2D) -> conv.Pose2D:
    return conv.compose_poses(correction, pose)


def test_with_views_a_jump_seen_from_one_spot_never_applies():
    gate = _views_gate()
    here = conv.Pose2D(1.0, 2.0, 0.3)
    twin = conv.Pose2D(-1.6, -1.9, 4.6)  # the X2's look-alike, 3.6 m away
    for _ in range(6):
        decision = gate.evaluate(here, twin)
        assert not decision.should_apply
        assert decision.status == "awaiting_view"
    assert gate.snapshot()["confirm_views"] == 1


def test_with_views_the_same_correction_from_another_spot_applies():
    gate = _views_gate()
    correction = conv.Pose2D(0.6, -0.2, math.radians(8.0))
    here = conv.Pose2D(0.0, 0.0, 0.0)
    assert not gate.evaluate(here, _corrected(correction, here)).should_apply
    # A step along: still the same view.
    near = conv.Pose2D(0.2, 0.0, math.radians(5.0))
    assert not gate.evaluate(near, _corrected(correction, near)).should_apply
    # A meter on, the same correction still fits: confirmed.
    there = conv.Pose2D(1.0, 0.3, math.radians(10.0))
    decision = gate.evaluate(there, _corrected(correction, there))
    assert decision.should_apply and decision.status == "apply_confirmed"


def test_with_views_a_turn_in_place_is_another_view():
    gate = _views_gate()
    correction = conv.Pose2D(0.0, 0.0, math.radians(12.0))
    here = conv.Pose2D(0.0, 0.0, 0.0)
    gate.evaluate(here, _corrected(correction, here))
    turned = conv.Pose2D(0.0, 0.0, math.radians(30.0))
    assert gate.evaluate(turned, _corrected(correction, turned)).should_apply


def test_with_views_a_look_alike_that_does_not_follow_the_robot_resets():
    gate = _views_gate()
    twin = conv.Pose2D(-1.6, -1.9, 4.6)
    here = conv.Pose2D(1.0, 2.0, 0.3)
    gate.evaluate(here, twin)
    # The robot walked a meter; the matcher found the same map pose again,
    # which is not where the old correction carries the robot now.
    walked = conv.Pose2D(1.0 + math.cos(0.3), 2.0 + math.sin(0.3), 0.3)
    decision = gate.evaluate(walked, twin)
    assert not decision.should_apply
    assert decision.confirm_count == 1


def test_with_views_off_for_one_check_same_spot_confirms():
    gate = _views_gate()
    here = conv.Pose2D(0.0, 0.0, 0.0)
    jump = conv.Pose2D(2.0, 0.0, 0.0)
    assert not gate.evaluate(here, jump, views=False).should_apply
    decision = gate.evaluate(here, jump, views=False)
    assert decision.should_apply and decision.status == "apply_confirmed"


def test_with_views_a_half_meter_correction_needs_confirming():
    gate = _views_gate()
    here = conv.Pose2D(0.0, 0.0, 0.0)
    decision = gate.evaluate(here, conv.Pose2D(0.5, 0.0, math.radians(10.0)))
    assert not decision.should_apply
    # Without views (wheels) the same is small and applies at once.
    assert (
        PoseJumpGate()
        .evaluate(here, conv.Pose2D(0.5, 0.0, math.radians(10.0)))
        .should_apply
    )


def test_awaiting_view_does_not_hold_the_drive():
    assert not should_hold_drive_for_pose_jump({"status": "awaiting_view"})


def test_gate_for_config_uses_views_only_with_movement_sensor_pose():
    from src.config import SlamConfig

    base = {"base": "b", "lidar": "front"}
    wheels = PoseJumpGate.for_config(SlamConfig.from_dict(base))
    assert not wheels.views and wheels.large_m == 0.75 and wheels.large_deg == 25.0
    lio = PoseJumpGate.for_config(
        SlamConfig.from_dict({**base, "movement_sensor_pose": True})
    )
    assert lio.views and lio.large_m == 0.5 and lio.large_deg == 10.0
    assert lio.view_m == 0.5 and lio.view_deg == 20.0
