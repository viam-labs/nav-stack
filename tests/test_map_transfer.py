import asyncio
import base64
import hashlib
import os
import time
from unittest.mock import MagicMock

import pytest

from src.config import MapSource
from src.models.slam import SlamService
from src.nav.stores import bundle, transfer
from src.nav.stores.locations import LocationStore
from src.nav.stores.maps import MapStore
from src.nav.stores.transfer import Transfers
from tests.test_map_bundle import _make_map


def _slam(store: MapStore) -> SlamService:
    slam = SlamService("slam")
    slam._map_store = store
    slam._manager = MagicMock()
    return slam


def _run(slam: SlamService, command: dict) -> dict:
    return asyncio.run(slam.do_command(command))


def test_a_map_downloads_and_uploads_in_pieces_by_docommand(tmp_path):
    robot_a = MapStore(str(tmp_path / "a" / "maps"))
    _make_map(robot_a)
    robot_a.set_active_map("office")
    slam_a = _slam(robot_a)

    export = _run(slam_a, {"command": "export_map"})
    received = b""
    while True:
        piece = _run(
            slam_a,
            {
                "command": "read_export",
                "path": export["path"],
                "offset": len(received),
                "length": 700,
            },
        )
        received += base64.b64decode(piece["data"])
        if piece["done"]:
            break
    assert len(received) == export["bytes"]
    assert hashlib.sha256(received).hexdigest() == export["sha256"]

    robot_b = MapStore(str(tmp_path / "b" / "maps"))
    robot_b.create_map("default")
    robot_b.set_active_map("default")
    slam_b = _slam(robot_b)
    begun = _run(
        slam_b,
        {"command": "upload_begin", "bytes": len(received), "sha256": export["sha256"]},
    )
    upload_id = begun["upload_id"]
    offset = 0
    for size in (500, 1000, len(received)):
        piece = received[offset : offset + size]
        if not piece:
            break
        reply = _run(
            slam_b,
            {
                "command": "upload_chunk",
                "upload_id": upload_id,
                "offset": offset,
                "data": base64.b64encode(piece).decode(),
            },
        )
        offset += len(piece)
        assert reply["received"] == offset
    result = _run(
        slam_b, {"command": "upload_finish", "upload_id": upload_id, "map": "office"}
    )
    assert result["map"] == "office"
    assert LocationStore(robot_b.handle("office").root).get("dock").x == 1.0
    assert list((tmp_path / "b" / "uploads").iterdir()) == []


def test_only_exports_can_be_read(tmp_path):
    robot = MapStore(str(tmp_path / "maps"))
    _make_map(robot)
    area = Transfers(tmp_path)
    for path in (
        robot.handle("office").root / "map.pgm",
        tmp_path / "exports" / ".." / "maps" / "office" / "map.yaml",
    ):
        with pytest.raises(ValueError, match="not an export"):
            area.read_export(str(path))


def test_an_upload_checks_order_size_and_hash(tmp_path):
    area = Transfers(tmp_path)
    data = b"0123456789" * 50
    sha = hashlib.sha256(data).hexdigest()

    upload_id = area.begin_upload(len(data), sha)["upload_id"]
    first = base64.b64encode(data[:200]).decode()
    area.write_chunk(upload_id, 0, first)
    area.write_chunk(upload_id, 0, first)  # resent after a lost reply
    with pytest.raises(ValueError, match="expected offset 200"):
        area.write_chunk(upload_id, 300, base64.b64encode(data[300:]).decode())
    with pytest.raises(ValueError, match="incomplete"):
        area.finish_upload(upload_id)

    upload_id = area.begin_upload(len(data), "0" * 64)["upload_id"]
    area.write_chunk(upload_id, 0, base64.b64encode(data).decode())
    with pytest.raises(ValueError, match="damaged"):
        area.finish_upload(upload_id)
    with pytest.raises(ValueError, match="no upload"):
        area.write_chunk(upload_id, 0, first)
    assert list((tmp_path / "uploads").iterdir()) == []

    with pytest.raises(ValueError, match="sha256"):
        area.begin_upload(10, "not-a-hash")
    with pytest.raises(ValueError, match="1 byte"):
        area.begin_upload(transfer.MAX_UPLOAD_BYTES + 1, sha)


def test_idle_uploads_and_old_exports_are_cleared(tmp_path):
    area = Transfers(tmp_path)
    upload_id = area.begin_upload(10, "a" * 64)["upload_id"]
    area._uploads[upload_id].last_unix = time.time() - transfer.UPLOAD_IDLE_S - 1
    old_export = tmp_path / "exports" / "office-old.tar.gz"
    old_export.parent.mkdir()
    old_export.write_bytes(b"x")
    past = time.time() - transfer.EXPORT_KEEP_S - 1
    os.utime(old_export, (past, past))

    area.begin_upload(10, "b" * 64)
    area.new_export_path("office")
    assert upload_id not in area._uploads
    assert not (tmp_path / "uploads" / f"{upload_id}.part").exists()
    assert not old_export.exists()


def _cfg(maps):
    return MagicMock(maps=maps)


def test_configured_maps_are_copied_once_and_never_over_the_robot_s_copy(tmp_path):
    source = MapStore(str(tmp_path / "source"))
    handle = _make_map(source)
    bundle.export_map(handle.root, tmp_path / "pkg" / "office.tar.gz")
    package_folder = tmp_path / "pkg"

    robot = MapStore(str(tmp_path / "robot"))
    slam = _slam(robot)
    cfg = _cfg([MapSource("office", str(package_folder / "office.tar.gz"))])
    slam._copy_configured_maps(cfg, "office")
    root = robot.handle("office").root
    assert LocationStore(root).get("dock").y == 2.0

    LocationStore(root).add("added-on-robot", 0.0, 0.0)
    slam._copy_configured_maps(cfg, "office")
    assert "added-on-robot" in {loc.name for loc in LocationStore(root).list()}


def test_a_configured_map_that_cannot_be_copied(tmp_path):
    robot = MapStore(str(tmp_path / "robot"))
    slam = _slam(robot)
    missing = _cfg([MapSource("lab", str(tmp_path / "nowhere"))])
    with pytest.raises(ValueError, match="could not copy map 'lab'"):
        slam._copy_configured_maps(missing, "lab")
    slam._copy_configured_maps(missing, "office")  # not the active map: logged only
    assert not robot.handle("lab").exists()


def test_registry_check_reports_a_missing_key_instead_of_raising(tmp_path, monkeypatch):
    monkeypatch.delenv("VIAM_API_KEY", raising=False)
    monkeypatch.delenv("VIAM_API_KEY_ID", raising=False)
    slam = _slam(MapStore(str(tmp_path)))
    out = _run(slam, {"command": "check_registry_access"})
    assert out["env_set"] == [] or "VIAM_API_KEY" not in out["env_set"]
    assert out["connect"].startswith("refused: ValueError")
