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
