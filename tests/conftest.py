"""Shared test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_lidar_feed():
    """Clouds one test's SLAM read must not reach another test's navigation."""
    from src.sensors import lidar_feed

    lidar_feed.clear()
    yield
    lidar_feed.clear()


@pytest.fixture(autouse=True)
def _maneuver_search_unhurried(monkeypatch):
    """A maneuver search finishes within one guard call, however slow the machine.

    On a robot a search gets 0.1 s per control tick and carries on in the
    next; a test that expects a plan from one call would then pass or fail
    with the runner's speed. Tests of that slicing set the budget themselves.
    """
    import math

    from src.nav.control.maneuver import ManeuverRunner

    monkeypatch.setattr(ManeuverRunner, "SEARCH_TICK_S", math.inf)
