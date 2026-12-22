import asyncio
import hashlib
import io
import json
import tarfile
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.geom import conversions as conv
from src.nav.stores import bundle
from src.nav.stores import zones as zmod
from src.nav.stores.locations import LocationStore
from src.nav.stores.maps import MapStore
from src.nav.stores.routes import RouteStore
from src.nav.stores.zones import ZoneStore
from src.slam_builtin import occupancy as occ
from src.slam_builtin import persistence


def _make_map(store: MapStore, name: str = "office"):
    handle = store.create_map(name)
    grid = occ.empty_grid(resolution=0.05, size_m=4.0)
    grid.log_odds[10:30, 20] = 3.0
    persistence.save_occupancy(handle.root, grid)
    _write_keyframes(handle.root, (handle.root / "map.pgm").read_bytes())
    LocationStore(handle.root).add("dock", 1.0, 2.0, 0.5)
    ZoneStore(handle.root).add(
        "rug", zmod.KEEPOUT, {"type": "circle", "center": [0, 0], "radius": 1.0}
    )
    RouteStore(handle.root).add("patrol", ["dock"])
    persistence.save_last_pose(handle.root, conv.Pose2D(1.0, 2.0, 0.0))
    (handle.root / "vision_keyframes.npz").write_bytes(b"camera keyframes")
    return handle


def _write_keyframes(map_dir, image: bytes) -> None:
    np.savez(
        map_dir / "keyframes.npz",
        image_sha1=np.array(hashlib.sha1(image).hexdigest()),
    )


def _tar_names(path) -> list:
    with tarfile.open(path) as tf:
        return sorted(m.name for m in tf.getmembers())


def test_a_map_exported_and_imported_elsewhere_arrives_whole(tmp_path):
    robot_a = MapStore(str(tmp_path / "a"))
    handle = _make_map(robot_a)
    created = json.loads((handle.root / "metadata.json").read_text())["created_unix"]

    out = bundle.export_map(handle.root, tmp_path / "office.tar.gz")
    assert _tar_names(out["path"]) == [
        "keyframes.npz",
        "map.pgm",
        "map.yaml",
        "metadata.json",
    ]
    assert out["notes"] == []

    robot_b = MapStore(str(tmp_path / "b"))
    result = bundle.import_map(robot_b, tmp_path / "office.tar.gz", name="copy")
    assert result["map"] == "copy"
    assert result["replaced"] is None
    copy = robot_b.handle("copy").root
    assert sorted(p.name for p in copy.iterdir()) == [
        "keyframes.npz",
        "map.pgm",
        "map.yaml",
        "metadata.json",
    ]
    assert (copy / "map.pgm").read_bytes() == (handle.root / "map.pgm").read_bytes()
    assert LocationStore(copy).get("dock").theta == 0.5
    assert ZoneStore(copy).get("rug").type == zmod.KEEPOUT
    assert RouteStore(copy).get("patrol").waypoints == ["dock"]
    record = json.loads((copy / "metadata.json").read_text())
    assert record["name"] == "copy"
    assert record["created_unix"] == created
    assert record["imported"]["from"] == str(tmp_path / "office.tar.gz")
    listed = {m["name"]: m for m in robot_b.list_maps()}
    assert listed["copy"]["has_occupancy"] is True
    assert listed["copy"]["resolution"] == pytest.approx(0.05)


def test_the_bundle_s_own_name_is_the_default(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "a")))
    bundle.export_map(handle.root, tmp_path / "anything.tar.gz")
    robot_b = MapStore(str(tmp_path / "b"))
    assert bundle.import_map(robot_b, tmp_path / "anything.tar.gz")["map"] == "office"


def test_camera_keyframes_and_pose_travel_only_when_asked(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "a")))
    out = bundle.export_map(
        handle.root, tmp_path / "full.tar.gz", include_camera=True, include_pose=True
    )
    assert "vision_keyframes.npz" in out["files"]
    assert "last_pose.json" in out["files"]

    robot_b = MapStore(str(tmp_path / "b"))
    plain = bundle.import_map(robot_b, tmp_path / "full.tar.gz", name="plain")
    files = plain["files"]
    assert "vision_keyframes.npz" in files and "last_pose.json" not in files
    assert any("last_pose.json" in note for note in plain["notes"])

    kept = bundle.import_map(
        robot_b, tmp_path / "full.tar.gz", name="restored", keep_pose=True
    )
    assert "last_pose.json" in kept["files"]


def test_keyframes_saved_for_another_image_are_left_out(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "a")))
    _write_keyframes(handle.root, b"some other image")

    out = bundle.export_map(handle.root, tmp_path / "office.tar.gz")
    assert "keyframes.npz" not in out["files"]
    assert any("keyframes.npz" in note for note in out["notes"])

    folder = tmp_path / "folder"
    folder.mkdir()
    for name in ("map.pgm", "map.yaml", "keyframes.npz"):
        (folder / name).write_bytes((handle.root / name).read_bytes())
    robot_b = MapStore(str(tmp_path / "b"))
    result = bundle.import_map(robot_b, folder, name="office")
    assert "keyframes.npz" not in result["files"]
    assert any("keyframes.npz" in note for note in result["notes"])


def test_an_existing_map_is_replaced_only_when_asked_and_never_the_live_one(tmp_path):
    robot = MapStore(str(tmp_path / "robot"))
    handle = _make_map(robot)
    bundle.export_map(handle.root, tmp_path / "office.tar.gz")
    LocationStore(handle.root).add("added-later", 0.0, 0.0)

    with pytest.raises(ValueError, match="already exists"):
        bundle.import_map(robot, tmp_path / "office.tar.gz")
    with pytest.raises(ValueError, match="SLAM is running on"):
        bundle.import_map(
            robot, tmp_path / "office.tar.gz", overwrite=True, live_map="office"
        )
    assert "added-later" in {loc.name for loc in LocationStore(handle.root).list()}

    result = bundle.import_map(robot, tmp_path / "office.tar.gz", overwrite=True)
    assert result["replaced"].startswith("office-before-import-")
    assert "added-later" not in {loc.name for loc in LocationStore(handle.root).list()}
    kept = robot.handle(result["replaced"]).root
    assert "added-later" in {loc.name for loc in LocationStore(kept).list()}


def test_an_older_map_folder_copied_by_hand_imports(tmp_path):
    source = tmp_path / "copied" / "old_map"
    source.mkdir(parents=True)
    grid = occ.empty_grid(resolution=0.05, size_m=2.0)
    persistence.save_occupancy(source, grid)
    (source / "metadata.json").write_text(
        json.dumps({"name": "old_map", "created_unix": 5.0, "resolution": 0.05})
    )
    (source / "locations.json").write_text(
        json.dumps([{"name": "dock", "x": 1.0, "y": 0.0, "theta": 0.0}])
    )
    (source / "routes.json").write_text(
        json.dumps([{"name": "loop", "waypoints": ["dock"]}])
    )
    (source / "sensor_calibration.json").write_text("{}")

    robot = MapStore(str(tmp_path / "robot"))
    result = bundle.import_map(robot, tmp_path / "copied")
    assert result["map"] == "old_map"
    assert result["files"] == ["map.pgm", "map.yaml", "metadata.json"]
    assert any("sensor_calibration.json" in note for note in result["notes"])
    root = robot.handle("old_map").root
    assert LocationStore(root).get("dock").x == 1.0
    assert RouteStore(root).get("loop").waypoints == ["dock"]


def _tar_with(path, files: dict) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))


def _grid_files(tmp_path) -> dict:
    folder = tmp_path / "grid"
    persistence.save_occupancy(folder, occ.empty_grid(resolution=0.05, size_m=2.0))
    return {name: (folder / name).read_bytes() for name in ("map.pgm", "map.yaml")}


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda f: f.pop("map.pgm"), "no map.pgm"),
        (lambda f: f.update({"map.pgm": b"P2 not binary"}), "unreadable"),
        (
            lambda f: f.update(
                {"map.yaml": f["map.yaml"].replace(b"map.pgm", b"map.png")}
            ),
            "map.png",
        ),
        (
            lambda f: f.update(
                {"map.yaml": f["map.yaml"].replace(b", 0.0]", b", 0.5]")}
            ),
            "rotated",
        ),
        (lambda f: f.update({"metadata.json": b"{not json"}), "unreadable"),
    ],
)
def test_a_bad_bundle_is_refused_and_leaves_nothing_behind(tmp_path, change, error):
    files = _grid_files(tmp_path)
    change(files)
    _tar_with(tmp_path / "bad.tar.gz", files)
    robot = MapStore(str(tmp_path / "robot"))
    with pytest.raises(ValueError, match=error):
        bundle.import_map(robot, tmp_path / "bad.tar.gz", name="bad")
    assert list(robot.maps_dir.iterdir()) == []


def test_unsafe_archive_paths_are_ignored(tmp_path):
    files = _grid_files(tmp_path)
    files["../escape.txt"] = b"x"
    files["/abs.txt"] = b"x"
    _tar_with(tmp_path / "odd.tar.gz", files)
    robot = MapStore(str(tmp_path / "robot" / "maps"))
    bundle.import_map(robot, tmp_path / "odd.tar.gz", name="ok")
    assert not (tmp_path / "robot" / "escape.txt").exists()
    assert sorted(p.name for p in robot.handle("ok").root.iterdir()) == [
        "map.pgm",
        "map.yaml",
        "metadata.json",
    ]


def test_list_maps_skips_an_import_still_being_checked(tmp_path):
    robot = MapStore(str(tmp_path))
    robot.create_map("office")
    (tmp_path / ".import-abc").mkdir()
    assert [m["name"] for m in robot.list_maps()] == ["office"]


def test_slam_service_exports_and_imports_by_docommand(tmp_path):
    asyncio.run(_export_and_import_by_docommand(tmp_path))


async def _export_and_import_by_docommand(tmp_path):
    from src.models.slam import SlamService

    store = MapStore(str(tmp_path / "maps"))
    _make_map(store)
    store.set_active_map("office")
    slam = SlamService("slam")
    slam._map_store = store
    slam._manager = MagicMock()

    out = await slam.do_command({"command": "export_map"})
    assert out["map"] == "office"
    assert out["path"].startswith(str(tmp_path / "exports" / "office-"))

    with pytest.raises(ValueError, match="SLAM is running on"):
        await slam.do_command(
            {"command": "import_map", "from": out["path"], "overwrite": True}
        )
    result = await slam.do_command(
        {"command": "import_map", "from": out["path"], "map": "office2"}
    )
    assert result["map"] == "office2"
    assert {m["name"] for m in store.list_maps()} == {"office", "office2"}
