"""Ackermann (car-like, no turn in place) support."""

from __future__ import annotations

import pytest

from src.config import ACKERMANN, NavConfig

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
