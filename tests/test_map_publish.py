import asyncio
import json
import re
import tarfile
from unittest.mock import MagicMock

import pytest

from src.config import MapSource, SlamConfig
from src.models.slam import SlamService
from src.nav.stores import bundle
from src.nav.stores.maps import MapStore
from src.nav.stores.publish import MapPublisher
from tests.test_map_bundle import _make_map

ORG = "aa83590f-a888-4b43-8cb9-9523747f33e0"
OTHER_ORG = "11111111-2222-3333-4444-555555555555"


class FakeRegistry:
    def __init__(self, *, fail: bool = False, hold: bool = False):
        self.calls = []
        self.fail = fail
        self.release = asyncio.Event()
        if not hold:
            self.release.set()

    async def upload(self, path, *, org_id, name, version):
        await self.release.wait()
        with tarfile.open(path) as tf:
            members = sorted(m.name for m in tf.getmembers())
        self.calls.append(
            {"org": org_id, "name": name, "version": version, "members": members}
        )
        if self.fail:
            raise RuntimeError("registry unreachable")
        return {"id": f"{org_id}/{name}", "version": version}


@pytest.fixture(autouse=True)
def _org_env(monkeypatch):
    monkeypatch.setenv("VIAM_PRIMARY_ORG_ID", ORG)


def _record(map_dir):
    return json.loads((map_dir / "metadata.json").read_text())


def test_a_save_uploads_the_saved_map_as_a_new_version(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "maps")))
    fake = FakeRegistry()

    async def go():
        publisher = MapPublisher(work_dir=tmp_path / "exports", upload=fake.upload)
        reply = publisher.request(handle.root, "office-map")
        await publisher.wait_idle()
        return reply

    reply = asyncio.run(go())
    assert reply == {"package": f"{ORG}/office-map", "state": "uploading"}
    [call] = fake.calls
    assert call["org"] == ORG and call["name"] == "office-map"
    assert re.match(r"^\d{4}-\d\d-\d\dT\d\d-\d\d-\d\dZ$", call["version"])
    assert call["members"] == ["keyframes.npz", "map.pgm", "map.yaml", "metadata.json"]
    entry = _record(handle.root)["registry"]
    assert entry["package"] == f"{ORG}/office-map"
    assert entry["version"] == call["version"]
    assert entry["last_error"] is None
    assert list((tmp_path / "exports").iterdir()) == []
    listed = MapStore(str(tmp_path / "maps")).list_maps()[0]
    assert listed["registry"]["version"] == call["version"]


def test_the_package_s_organization_and_a_missing_one(tmp_path, monkeypatch):
    handle = _make_map(MapStore(str(tmp_path / "maps")))
    fake = FakeRegistry()

    async def go():
        publisher = MapPublisher(work_dir=tmp_path / "exports", upload=fake.upload)
        publisher.request(handle.root, f"{OTHER_ORG}/shared-map")
        await publisher.wait_idle()
        monkeypatch.delenv("VIAM_PRIMARY_ORG_ID")
        with pytest.raises(ValueError, match="no organization"):
            publisher.request(handle.root, "office-map")

    asyncio.run(go())
    assert fake.calls[0]["org"] == OTHER_ORG


def test_a_failed_upload_is_recorded_and_keeps_the_last_good_version(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "maps")))

    async def go(fake):
        publisher = MapPublisher(work_dir=tmp_path / "exports", upload=fake.upload)
        publisher.request(handle.root, "office-map")
        await publisher.wait_idle()

    asyncio.run(go(FakeRegistry()))
    good = _record(handle.root)["registry"]["version"]
    asyncio.run(go(FakeRegistry(fail=True)))
    entry = _record(handle.root)["registry"]
    assert entry["version"] == good
    assert "registry unreachable" in entry["last_error"]
    assert list((tmp_path / "exports").iterdir()) == []


def test_a_save_during_an_upload_is_uploaded_after_it(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "maps")))
    fake = FakeRegistry(hold=True)

    async def go():
        publisher = MapPublisher(work_dir=tmp_path / "exports", upload=fake.upload)
        first = publisher.request(handle.root, "office-map")
        await asyncio.sleep(0.05)
        second = publisher.request(handle.root, "office-map")
        third = publisher.request(handle.root, "office-map")
        fake.release.set()
        await publisher.wait_idle()
        return first, second, third

    first, second, third = asyncio.run(go())
    assert first["state"] == "uploading"
    assert second["state"] == third["state"] == "queued after the upload in progress"
    assert len(fake.calls) == 2  # the two later saves are one upload of the latest


def _repair(states):
    it = iter(states)
    last = {}

    def state():
        nonlocal last
        last = next(it, last)
        return last

    return state


@pytest.mark.parametrize(
    "states, uploads",
    [
        (
            [{"state": "running", "started_at": 9e12}] * 2
            + [{"state": "done", "started_at": 9e12, "applied": True}],
            2,
        ),
        (
            [
                {"state": "running", "started_at": 9e12},
                {"state": "done", "started_at": 9e12, "applied": None},
            ],
            1,
        ),
        ([{"state": "done", "started_at": 0.0, "applied": True}], 1),
    ],
    ids=["repair applied", "repair not applied", "repair from before the save"],
)
def test_a_repair_that_changes_the_map_is_uploaded_too(tmp_path, states, uploads):
    handle = _make_map(MapStore(str(tmp_path / "maps")))
    fake = FakeRegistry()

    async def go():
        publisher = MapPublisher(
            work_dir=tmp_path / "exports",
            upload=fake.upload,
            repair_state=_repair(states),
            repair_poll_s=0.01,
        )
        publisher.request(handle.root, "office-map")
        await publisher.wait_idle()

    asyncio.run(go())
    assert len(fake.calls) == uploads


def _slam_with(store, maps, fake):
    slam = SlamService("slam")
    slam._map_store = store
    slam._manager = MagicMock()
    slam._manager.save_map = MagicMock(return_value={})
    slam._cfg = MagicMock(maps=maps)
    slam._publisher = MapPublisher(
        work_dir=store.maps_dir.parent / "exports", upload=fake.upload
    )
    return slam


def test_save_map_uploads_maps_with_a_to_and_on_request(tmp_path):
    store = MapStore(str(tmp_path / "maps"))
    _make_map(store, "office")
    _make_map(store, "lab")
    fake = FakeRegistry()
    slam = _slam_with(store, [MapSource("office", target="office-map")], fake)

    async def go():
        store.set_active_map("office")
        office = await slam.do_command({"command": "save_map"})
        store.set_active_map("lab")
        lab = await slam.do_command({"command": "save_map"})
        once = await slam.do_command({"command": "save_map", "to": "lab-copy"})
        await slam._publisher.wait_idle()
        return office, lab, once

    office, lab, once = asyncio.run(go())
    assert office["registry"]["package"] == f"{ORG}/office-map"
    assert "registry" not in lab
    assert once["registry"]["package"] == f"{ORG}/lab-copy"
    # Two maps upload side by side, so either may finish first.
    assert sorted(c["name"] for c in fake.calls) == ["lab-copy", "office-map"]


def test_a_new_from_folder_alone_does_not_restart_slam(tmp_path):
    store = MapStore(str(tmp_path / "maps"))
    store.create_map("office")
    store.set_active_map("office")
    attrs = {
        "base": "b",
        "lidar": "l",
        "maps": [{"name": "office", "from": "/pkgs/office-map-v1"}],
    }
    slam = SlamService("slam")
    slam._map_store = store
    slam._manager = MagicMock()
    slam._cfg = SlamConfig.from_dict(attrs)
    lidar = object()
    slam._last_dependencies = {"lidar": lidar}

    newer = {**attrs, "maps": [{"name": "office", "from": "/pkgs/office-map-v2"}]}
    assert slam._only_maps_changed(SlamConfig.from_dict(newer), {"lidar": lidar})
    with_to = {**attrs, "maps": [{"name": "office", "from": "/x", "to": "office-map"}]}
    assert slam._only_maps_changed(SlamConfig.from_dict(with_to), {"lidar": lidar})
    # Anything else still rebuilds SLAM.
    assert not slam._only_maps_changed(SlamConfig.from_dict(attrs), {"lidar": lidar})
    assert not slam._only_maps_changed(
        SlamConfig.from_dict({**newer, "mode": "localizing"}), {"lidar": lidar}
    )
    assert not slam._only_maps_changed(SlamConfig.from_dict(newer), {"lidar": object()})


def test_an_imported_bundle_does_not_carry_the_other_robot_s_registry_entry(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "a")))
    fake = FakeRegistry()

    async def go():
        publisher = MapPublisher(work_dir=tmp_path / "exports", upload=fake.upload)
        publisher.request(handle.root, "office-map")
        await publisher.wait_idle()

    asyncio.run(go())
    bundle.export_map(handle.root, tmp_path / "office.tar.gz")
    robot_b = MapStore(str(tmp_path / "b"))
    bundle.import_map(robot_b, tmp_path / "office.tar.gz")
    assert "registry" not in _record(robot_b.handle("office").root)


def test_reconfigure_with_a_new_map_entry_copies_it_and_keeps_slam_running(tmp_path):
    from viam.proto.app.robot import ServiceConfig
    from viam.utils import dict_to_struct

    source = MapStore(str(tmp_path / "source"))
    bundle.export_map(_make_map(source).root, tmp_path / "lab.tar.gz")
    store = MapStore(str(tmp_path / "maps"))
    store.create_map("office")
    store.set_active_map("office")
    attrs = {"base": "b", "lidar": "l", "maps_dir": str(tmp_path / "maps")}
    slam = SlamService("slam")
    slam._map_store = store
    manager = MagicMock()
    slam._manager = manager
    slam._cfg = SlamConfig.from_dict(attrs)
    running_cfg = slam._cfg
    slam._last_dependencies = {}

    newer = {**attrs, "maps": [{"name": "lab", "from": str(tmp_path / "lab.tar.gz")}]}
    slam.reconfigure(ServiceConfig(name="slam", attributes=dict_to_struct(newer)), {})

    manager.shutdown.assert_not_called()
    assert slam._cfg is running_cfg
    assert [m.name for m in slam._cfg.maps] == ["lab"]
    assert store.handle("lab").exists()
    assert store.get_active_map_name() == "office"


def test_set_map_registry_stores_the_setting_and_uploads_every_save(tmp_path):
    store = MapStore(str(tmp_path / "maps"))
    _make_map(store, "office")
    fake = FakeRegistry()
    slam = _slam_with(store, [], fake)

    async def go():
        store.set_active_map("office")
        on = await slam.do_command(
            {"command": "set_map_registry", "enabled": True, "package": "office-map"}
        )
        await slam._publisher.wait_idle()
        listed = await slam.do_command({"command": "list_maps"})
        saved = await slam.do_command({"command": "save_map"})
        await slam._publisher.wait_idle()
        return on, listed, saved

    on, listed, saved = asyncio.run(go())
    target = f"{ORG}/office-map"
    # Turning it on uploads the map as last saved right away.
    assert on["save_to"] == {"package": target, "set_in": "map"}
    assert on["registry"] == {"package": target, "state": "uploading"}
    assert _record(store.handle("office").root)["save_to"] == target
    office = next(m for m in listed["maps"] if m["name"] == "office")
    assert office["save_to"] == {"package": target, "set_in": "map"}
    # Every save after that uploads too.
    assert saved["registry"]["package"] == target
    assert [c["name"] for c in fake.calls] == ["office-map", "office-map"]


def test_set_map_registry_off_stops_uploads(tmp_path):
    store = MapStore(str(tmp_path / "maps"))
    _make_map(store, "office")
    fake = FakeRegistry()
    slam = _slam_with(store, [], fake)

    async def go():
        store.set_active_map("office")
        await slam.do_command(
            {"command": "set_map_registry", "enabled": True, "package": "office-map"}
        )
        await slam._publisher.wait_idle()
        off = await slam.do_command({"command": "set_map_registry", "enabled": False})
        saved = await slam.do_command({"command": "save_map"})
        listed = await slam.do_command({"command": "list_maps"})
        return off, saved, listed

    off, saved, listed = asyncio.run(go())
    assert off == {"map": "office", "save_to": None}
    assert "save_to" not in _record(store.handle("office").root)
    assert "registry" not in saved
    assert "save_to" not in listed["maps"][0]
    assert len(fake.calls) == 1


def test_set_map_registry_names_the_package_after_the_machine_and_map(
    tmp_path, monkeypatch
):
    from src.nav.stores import registry

    async def machine_name():
        return "tracer2a"

    monkeypatch.setattr(registry, "machine_name", machine_name)
    store = MapStore(str(tmp_path / "maps"))
    store.create_map("second floor")  # never saved: nothing to upload yet
    fake = FakeRegistry()
    slam = _slam_with(store, [], fake)

    on = asyncio.run(
        slam.do_command(
            {"command": "set_map_registry", "map": "second floor", "enabled": True}
        )
    )
    assert on["save_to"]["package"] == f"{ORG}/tracer2a-second-floor"
    assert "registry" not in on
    assert fake.calls == []


def test_a_map_with_to_in_the_config_is_set_there(tmp_path):
    store = MapStore(str(tmp_path / "maps"))
    _make_map(store, "office")
    slam = _slam_with(store, [MapSource("office", target="office-map")], FakeRegistry())

    async def go():
        listed = await slam.do_command({"command": "list_maps"})
        with pytest.raises(ValueError, match="machine config"):
            await slam.do_command(
                {"command": "set_map_registry", "map": "office", "enabled": False}
            )
        return listed

    listed = asyncio.run(go())
    assert listed["maps"][0]["save_to"] == {
        "package": f"{ORG}/office-map",
        "set_in": "config",
    }


def test_an_imported_bundle_does_not_carry_the_other_robot_s_save_to(tmp_path):
    handle = _make_map(MapStore(str(tmp_path / "a")))
    handle.record.update(lambda d: d.__setitem__("save_to", f"{ORG}/office-map"))
    bundle.export_map(handle.root, tmp_path / "office.tar.gz")
    robot_b = MapStore(str(tmp_path / "b"))
    bundle.import_map(robot_b, tmp_path / "office.tar.gz")
    assert "save_to" not in _record(robot_b.handle("office").root)


@pytest.mark.parametrize(
    "machine, map_name, expected",
    [
        ("tracer2a", "office", "tracer2a-office"),
        ("tracer2a", "second floor", "tracer2a-second-floor"),
        ("tracer2a-main", "new_viam_map3", "tracer2a-main-new_viam_map3"),
        ("", "office", "office"),
        ("my.robot", " lab  2 ", "my-robot-lab-2"),
    ],
)
def test_package_names_for_a_machine_s_map(machine, map_name, expected):
    from src.nav.stores.registry import package_name_for

    assert package_name_for(machine, map_name) == expected


def test_machine_name_falls_back_to_the_address_then_the_part(monkeypatch):
    from src.nav.stores import registry

    async def no_viam():
        raise RuntimeError("offline")

    monkeypatch.setattr(registry, "_connect", no_viam)
    monkeypatch.setenv("VIAM_MACHINE_ID", "m-1")
    monkeypatch.setenv("VIAM_MACHINE_FQDN", "tracer2a-main.np0jy9por7.viam.cloud")
    monkeypatch.setenv("VIAM_MACHINE_PART_ID", "0e66fe9f-495b-439e-8065-577442f866f1")
    assert asyncio.run(registry.machine_name()) == "tracer2a-main"
    monkeypatch.delenv("VIAM_MACHINE_FQDN")
    assert asyncio.run(registry.machine_name()) == "0e66fe9f"


def test_machine_name_comes_from_viam_first(monkeypatch):
    from types import SimpleNamespace

    from src.nav.stores import registry

    asked = []

    class App:
        async def get_robot(self, robot_id):
            asked.append(robot_id)
            return SimpleNamespace(name="tracer2a")

    closed = []

    async def connect():
        return SimpleNamespace(app_client=App(), close=lambda: closed.append(1))

    monkeypatch.setattr(registry, "_connect", connect)
    monkeypatch.setenv("VIAM_MACHINE_ID", "m-1")
    monkeypatch.setenv("VIAM_MACHINE_FQDN", "tracer2a-main.np0jy9por7.viam.cloud")
    assert asyncio.run(registry.machine_name()) == "tracer2a"
    assert asked == ["m-1"] and closed == [1]
