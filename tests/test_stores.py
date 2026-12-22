import json
import os
import threading

import pytest

from src.nav.stores import zones as zmod
from src.nav.stores.locations import LocationStore
from src.nav.stores.maps import MapStore
from src.nav.stores.routes import RouteStore
from src.nav.stores.zones import ZoneStore
from src.slam_builtin import occupancy as occ
from src.slam_builtin import persistence


# -- locations ---------------------------------------------------------------
def test_location_crud(tmp_path):
    store = LocationStore(tmp_path)
    store.add("kitchen", 1.0, 2.0, 0.5)
    assert store.get("kitchen").x == 1.0
    with pytest.raises(ValueError):
        store.add("kitchen", 0, 0)

    store.update("kitchen", x=3.0, new_name="galley")
    assert store.get("galley").x == 3.0
    with pytest.raises(KeyError):
        store.get("kitchen")

    # Persistence across reload.
    reloaded = LocationStore(tmp_path)
    assert reloaded.get("galley").x == 3.0

    reloaded.delete("galley")
    assert reloaded.list() == []


def test_location_invalid_name(tmp_path):
    store = LocationStore(tmp_path)
    with pytest.raises(ValueError):
        store.add("bad/name", 0, 0)


def test_location_allows_dot_and_at(tmp_path):
    store = LocationStore(tmp_path)
    store.add("matt.vella@viam.com", 1.0, 2.0, 0.0)
    assert store.get("matt.vella@viam.com").x == 1.0
    store.add("desk.3", 0.5, 0.5)
    assert "desk.3" in {loc.name for loc in store.list()}


# -- routes ------------------------------------------------------------------
def test_route_and_waypoint_crud(tmp_path):
    store = RouteStore(tmp_path)
    store.add("patrol", ["dock", "kitchen"])
    assert store.get("patrol").waypoints == ["dock", "kitchen"]
    with pytest.raises(ValueError):
        store.add("patrol", [])

    store.add_waypoint("patrol", "lobby")
    store.add_waypoint("patrol", "lab", index=1)
    assert store.get("patrol").waypoints == ["dock", "lab", "kitchen", "lobby"]

    store.update_waypoint("patrol", 1, "office")
    assert store.get("patrol").waypoints[1] == "office"

    store.move_waypoint("patrol", 0, 2)
    assert store.get("patrol").waypoints == ["office", "kitchen", "dock", "lobby"]

    store.remove_waypoint("patrol", location="kitchen")
    store.remove_waypoint("patrol", index=0)
    assert store.get("patrol").waypoints == ["dock", "lobby"]

    store.set_waypoints("patrol", ["a", "b"])
    assert store.list_waypoints("patrol") == ["a", "b"]
    store.clear_waypoints("patrol")
    assert store.get("patrol").waypoints == []

    store.update("patrol", new_name="loop")
    assert store.get("loop").name == "loop"
    with pytest.raises(KeyError):
        store.get("patrol")

    reloaded = RouteStore(tmp_path)
    assert reloaded.get("loop").waypoints == []
    reloaded.delete("loop")
    assert reloaded.list() == []


def test_renaming_or_deleting_a_location_updates_routes(tmp_path):
    locations = LocationStore(tmp_path)
    for name in ("dock", "kitchen"):
        locations.add(name, 0.0, 0.0)
    routes = RouteStore(tmp_path)
    routes.add("a", ["dock", "kitchen", "dock"])
    routes.add("b", ["kitchen"])

    LocationStore(tmp_path).update("kitchen", new_name="galley")
    routes = RouteStore(tmp_path)
    assert routes.get("a").waypoints == ["dock", "galley", "dock"]
    assert routes.get("b").waypoints == ["galley"]

    LocationStore(tmp_path).delete("dock")
    assert RouteStore(tmp_path).get("a").waypoints == ["galley"]

    LocationStore(tmp_path).delete_all()
    routes = RouteStore(tmp_path)
    assert [r.name for r in routes.list()] == ["a", "b"]
    assert all(r.waypoints == [] for r in routes.list())


def test_route_invalid_name_and_index(tmp_path):
    store = RouteStore(tmp_path)
    with pytest.raises(ValueError):
        store.add("bad/name")
    store.add("ok", ["a"])
    with pytest.raises(ValueError):
        store.add_waypoint("ok", "b", index=5)
    with pytest.raises(ValueError):
        store.remove_waypoint("ok")


# -- maps --------------------------------------------------------------------
def test_map_store_lifecycle(tmp_path):
    store = MapStore(str(tmp_path))
    store.create_map("floor1")
    store.set_active_map("floor1")
    assert store.get_active_map_name() == "floor1"

    store.get_or_create_map("floor2")
    names = {m["name"] for m in store.list_maps()}
    assert names == {"floor1", "floor2"}

    store.rename_map("floor1", "ground")
    assert store.get_active_map_name() == "ground"

    store.delete_map("ground")
    assert store.get_active_map_name() is None
    assert {m["name"] for m in store.list_maps()} == {"floor2"}


def test_map_duplicate_rejected(tmp_path):
    store = MapStore(str(tmp_path))
    store.create_map("a")
    with pytest.raises(ValueError):
        store.create_map("a")


def test_locations_zones_and_routes_share_the_map_s_metadata_json(tmp_path):
    handle = MapStore(str(tmp_path)).create_map("floor1")
    LocationStore(handle.root).add("dock", 1.0, 2.0)
    ZoneStore(handle.root).add(
        "rug", zmod.KEEPOUT, {"type": "circle", "center": [0, 0], "radius": 1.0}
    )
    RouteStore(handle.root).add("patrol", ["dock"])

    assert sorted(p.name for p in handle.root.iterdir()) == ["metadata.json"]
    record = json.loads((handle.root / "metadata.json").read_text())
    assert record["name"] == "floor1"
    assert record["created_unix"] <= record["updated_unix"]
    assert [loc["name"] for loc in record["locations"]] == ["dock"]
    assert [z["name"] for z in record["zones"]] == ["rug"]
    assert record["routes"] == [{"name": "patrol", "waypoints": ["dock"]}]


def test_a_map_saved_with_the_older_files_reads_and_moves_them_in(tmp_path):
    root = tmp_path / "floor1"
    root.mkdir()
    old_meta = {
        "name": "floor1",
        "created_unix": 1000.0,
        "updated_unix": 1000.0,
        "resolution": 0.05,
        "frame": "map",
    }
    (root / "metadata.json").write_text(json.dumps(old_meta))
    (root / "locations.json").write_text(
        json.dumps([{"name": "dock", "x": 1.0, "y": 2.0, "theta": 0.0}])
    )
    zone = {
        "name": "rug",
        "type": "keepout",
        "geometry": {"type": "circle", "center": [0, 0], "radius": 1.0},
        "speed_pct": None,
    }
    (root / "zones.json").write_text(json.dumps([zone]))
    (root / "routes.json").write_text(
        json.dumps([{"name": "patrol", "waypoints": ["dock"]}])
    )

    # Reading leaves the folder as it was.
    assert LocationStore(root).get("dock").y == 2.0
    assert ZoneStore(root).get("rug").type == zmod.KEEPOUT
    assert RouteStore(root).get("patrol").waypoints == ["dock"]
    assert (root / "locations.json").exists()

    # The first edit carries all three sections into metadata.json.
    LocationStore(root).add("lobby", 3.0, 4.0)
    assert sorted(p.name for p in root.iterdir()) == ["metadata.json"]
    record = json.loads((root / "metadata.json").read_text())
    assert record["created_unix"] == 1000.0
    assert record["updated_unix"] > 1000.0
    assert "resolution" not in record and "frame" not in record
    assert [loc["name"] for loc in record["locations"]] == ["dock", "lobby"]
    assert record["zones"] == [zone]
    assert record["routes"] == [{"name": "patrol", "waypoints": ["dock"]}]


def test_an_unreadable_record_is_kept_aside_not_overwritten(tmp_path):
    (tmp_path / "metadata.json").write_text('{"locations": [')
    assert LocationStore(tmp_path).list() == []

    LocationStore(tmp_path).add("dock", 0.0, 0.0)
    aside = [p.name for p in tmp_path.glob("metadata.json.unreadable-*")]
    assert len(aside) == 1
    assert (tmp_path / aside[0]).read_text() == '{"locations": ['
    assert [loc.name for loc in LocationStore(tmp_path).list()] == ["dock"]


def test_edits_to_different_sections_at_once_all_land(tmp_path):
    def add_locations():
        for i in range(30):
            LocationStore(tmp_path).add(f"loc{i}", float(i), 0.0)

    def add_zones():
        for i in range(30):
            ZoneStore(tmp_path).add(
                f"zone{i}",
                zmod.KEEPOUT,
                {"type": "circle", "center": [float(i), 0.0], "radius": 0.5},
            )

    threads = [
        threading.Thread(target=add_locations),
        threading.Thread(target=add_zones),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(LocationStore(tmp_path).list()) == 30
    assert len(ZoneStore(tmp_path).list()) == 30


def test_list_maps_reads_resolution_from_map_yaml_and_the_last_save(tmp_path):
    store = MapStore(str(tmp_path))
    handle = store.create_map("floor1")
    listed = store.list_maps()[0]
    assert listed["resolution"] is None
    created = listed["created_unix"]
    assert created is not None

    grid = occ.empty_grid(resolution=0.1, size_m=2.0)
    persistence.save_occupancy(handle.root, grid)
    os.utime(handle.root / "map.pgm", (created + 50.0, created + 50.0))
    listed = store.list_maps()[0]
    assert listed["resolution"] == pytest.approx(0.1)
    assert listed["updated_unix"] == pytest.approx(created + 50.0)
    assert listed["created_unix"] == created
    assert listed["frame"] == "map"

    store.rename_map("floor1", "ground")
    renamed = store.list_maps()[0]
    assert renamed["name"] == "ground"
    assert renamed["created_unix"] == created
    record = json.loads((tmp_path / "ground" / "metadata.json").read_text())
    assert record["name"] == "ground"


# -- zones -------------------------------------------------------------------
def test_zone_crud_and_validation(tmp_path):
    store = ZoneStore(tmp_path)
    store.add("rug", zmod.KEEPOUT, {"type": "circle", "center": [0, 0], "radius": 1.0})
    store.add(
        "lobby",
        zmod.SPEED_LIMIT,
        {"type": "box", "center": [2, 2], "size": [1, 1]},
        speed_pct=30,
    )
    assert len(store.list()) == 2
    assert len(store.list(zmod.KEEPOUT)) == 1

    with pytest.raises(ValueError):
        store.add(
            "nospeed",
            zmod.SPEED_LIMIT,
            {"type": "circle", "center": [0, 0], "radius": 1},
        )

    with pytest.raises(ValueError):
        store.add("badtype", "lava", {"type": "circle", "center": [0, 0], "radius": 1})

    store.delete("rug")
    assert len(store.list()) == 1


def test_zone_rasterize_keepout():
    zones = [
        zmod.Zone(
            "box",
            zmod.KEEPOUT,
            {"type": "box", "center": [0.5, 0.5], "size": [1.0, 1.0]},
        )
    ]
    mask = zmod.rasterize_zones(
        zones,
        zmod.KEEPOUT,
        width=2,
        height=2,
        resolution=1.0,
        origin_x=0.0,
        origin_y=0.0,
    )
    assert mask.shape == (2, 2)
    # The box covers the cell whose center is (0.5, 0.5) -> index (0,0).
    assert mask[0, 0] == 100


def test_zone_rasterize_speed_most_restrictive():
    zones = [
        zmod.Zone(
            "a",
            zmod.SPEED_LIMIT,
            {"type": "circle", "center": [0.5, 0.5], "radius": 5},
            speed_pct=50,
        ),
        zmod.Zone(
            "b",
            zmod.SPEED_LIMIT,
            {"type": "circle", "center": [0.5, 0.5], "radius": 5},
            speed_pct=20,
        ),
    ]
    mask = zmod.rasterize_zones(
        zones,
        zmod.SPEED_LIMIT,
        width=1,
        height=1,
        resolution=1.0,
        origin_x=0.0,
        origin_y=0.0,
    )
    assert mask[0, 0] == 20


def test_zone_rasterize_polygon():
    poly = {"type": "polygon", "points": [[0, 0], [3, 0], [3, 3], [0, 3]]}
    zones = [zmod.Zone("p", zmod.KEEPOUT, poly)]
    mask = zmod.rasterize_zones(
        zones,
        zmod.KEEPOUT,
        width=3,
        height=3,
        resolution=1.0,
        origin_x=0.0,
        origin_y=0.0,
    )
    # All 9 cell centers (0.5/1.5/2.5) fall inside the 3x3 polygon.
    assert (mask == 100).sum() == 9


def test_apply_keepout_and_speed_pct_at():
    import numpy as np

    grid = np.zeros((2, 2), dtype=np.int16)
    keepout = np.array([[100, 0], [0, 0]], dtype=np.int8)
    out = zmod.apply_keepout_to_grid(grid, keepout)
    assert out[0, 0] == 100
    assert out[0, 1] == 0

    speed = np.array([[0, 40], [0, 0]], dtype=np.int8)
    assert zmod.speed_pct_at(speed, 1.0, 0.0, 0.0, 1.5, 0.5) == 40.0
    assert zmod.speed_pct_at(speed, 1.0, 0.0, 0.0, 0.5, 0.5) is None


def test_apply_speed_zone_limit_caps_only_above_zone_max():
    """A zone caps linear speed. Slower commands, and yaw, are not scaled."""
    from src.nav.io.viam_io import _sanitize_base_cmd

    # 30% of 0.50 m/s is 0.15. 0.30 is over the cap; yaw stays.
    vx, vy, w = zmod.apply_speed_zone_limit(0.30, 0.0, 0.50, 30.0, max_linear_mps=0.50)
    assert abs(vx - 0.15) < 1e-9
    assert w == 0.50
    sx, _, sw = _sanitize_base_cmd(vx, vy, w)
    assert sx != 0.0

    # Already under the cap: reverse and its yaw are untouched.
    vx, vy, w = zmod.apply_speed_zone_limit(-0.10, 0.0, 0.20, 30.0, max_linear_mps=0.50)
    assert vx == -0.10
    assert w == 0.20

    # Cap below the spin threshold with a hard yaw: stay a translating command.
    vx, vy, w = zmod.apply_speed_zone_limit(0.40, 0.0, 1.0, 20.0, max_linear_mps=0.50)
    assert abs(vx) >= 0.125
    assert abs(w) <= 0.25
    sx, _, sw = _sanitize_base_cmd(vx, vy, w)
    assert sx != 0.0
    assert abs(sw) > 0.0

    # Pure spin is not a linear overspeed.
    vx, vy, w = zmod.apply_speed_zone_limit(0.0, 0.0, 0.8, 30.0, max_linear_mps=0.50)
    assert vx == 0.0
    assert w == 0.8


def test_zone_mask_publisher_rerasterizes_on_map_change():
    import numpy as np

    pub = zmod.ZoneMaskPublisher()
    pub.set_zones(
        [
            zmod.Zone(
                "k",
                zmod.KEEPOUT,
                {"type": "circle", "center": [0.5, 0.5], "radius": 0.4},
            )
        ]
    )
    m1 = {
        "grid": np.zeros((2, 2), dtype=np.int16),
        "resolution": 1.0,
        "origin_x": 0.0,
        "origin_y": 0.0,
    }
    masks = pub.masks_for(m1)
    assert masks is not None
    assert masks.keepout[0, 0] == 100
    rev = pub.revision
    m2 = {
        "grid": np.zeros((4, 4), dtype=np.int16),
        "resolution": 0.5,
        "origin_x": 0.0,
        "origin_y": 0.0,
    }
    masks2 = pub.masks_for(m2)
    assert masks2.keepout.shape == (4, 4)
    assert pub.revision == rev  # re-rasterize does not bump revision
