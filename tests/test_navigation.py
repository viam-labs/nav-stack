"""Lightweight navigation model smoke tests (builtin path)."""

import asyncio

import pytest

pytest.importorskip("viam")

from src.models.navigation import NavigationService


def test_do_command_raises_when_unconfigured():
    nav = NavigationService("nav")
    with pytest.raises(RuntimeError, match="not configured"):
        asyncio.run(nav.do_command({"command": "get_status"}))


def test_refresh_zone_masks_raises_when_unconfigured():
    nav = NavigationService("nav")
    with pytest.raises(RuntimeError, match="not configured"):
        nav._refresh_zone_masks()


@pytest.mark.asyncio
async def test_verify_pose_between_route_legs_calls_slam_check(monkeypatch):
    """Between waypoints, nav should ask SLAM to check_localization."""
    from unittest.mock import AsyncMock

    from src.config import BuiltinNavConfig, NavConfig
    from src.runtime import register_slam_service, unregister_slam_service

    nav = NavigationService("nav")
    nav._cfg = NavConfig(
        slam_service="slam-test-verify",
        base="base",
        builtin=BuiltinNavConfig(route_verify_pose=True),
    )
    slam = AsyncMock()
    slam.do_command = AsyncMock(
        return_value={"status": "ok", "corrected": False, "score": 0.8}
    )
    register_slam_service("slam-test-verify", slam)
    try:
        out = await nav._verify_pose_between_route_legs()
        assert out["status"] == "ok"
        slam.do_command.assert_awaited_with(
            {
                "command": "check_localization",
                "full_map_escalation": "still_bad",
            }
        )
    finally:
        unregister_slam_service("slam-test-verify")


@pytest.mark.asyncio
async def test_verify_pose_between_route_legs_can_disable():
    from src.config import BuiltinNavConfig, NavConfig

    nav = NavigationService("nav")
    nav._cfg = NavConfig(
        slam_service="slam",
        base="base",
        builtin=BuiltinNavConfig(route_verify_pose=False),
    )
    out = await nav._verify_pose_between_route_legs()
    assert out["status"] == "skipped"
    assert out["reason"] == "disabled"


@pytest.fixture
def nav_with_dock(tmp_path):
    """A nav service whose active map has the location ``dock`` at (1, 2, 0.5)."""
    from src.nav.stores.locations import LocationStore
    from src.nav.stores.maps import MapStore

    handle = MapStore(str(tmp_path)).create_map("floor1")
    LocationStore(handle.root).add("dock", 1.0, 2.0, 0.5)
    nav = NavigationService("nav")
    nav._active_handle = lambda: handle
    return nav


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"pose": {"x": 3.0, "y": 4.0, "theta": 1.0}}, ("dock", 3.0, 4.0, 1.0)),
        ({"x": 3.0, "y": 4.0, "theta": 1.0}, ("dock", 3.0, 4.0, 1.0)),
        # Fields left out keep their value, 0 is a value, and a rename still works.
        ({"pose": {"x": 0.0, "y": 4.0}}, ("dock", 0.0, 4.0, 0.5)),
        ({"pose": {"x": 3.0}, "new_name": "bay"}, ("bay", 3.0, 2.0, 0.5)),
        ({"new_name": "bay"}, ("bay", 1.0, 2.0, 0.5)),
    ],
)
def test_update_location_takes_a_pose_as_add_location_does(
    nav_with_dock, fields, expected
):
    nav = nav_with_dock
    out = nav._cmd_update_location(
        {"command": "update_location", "name": "dock", **fields}
    )
    name, x, y, theta = expected
    want = {"name": name, "x": x, "y": y, "theta": theta}
    assert out == {"location": want}
    assert nav._cmd_list_locations({}) == {"locations": [want]}


def test_update_location_rejects_a_pose_that_is_not_an_object(nav_with_dock):
    with pytest.raises(ValueError, match="pose must be"):
        nav_with_dock._cmd_update_location({"name": "dock", "pose": "3,4"})
    assert nav_with_dock._cmd_get_location({"name": "dock"})["location"]["x"] == 1.0
