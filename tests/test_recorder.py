"""Recording what builtin SLAM reads (``record_dir``), and replaying it.

A recording keeps each lidar's clouds as the driver sent them, with when each
was asked for, arrived and was measured, plus the odometry, the lean sensor
and SLAM's own pose; ``tools/navstack_recording.py`` lays it out as a run the
replay harness reads, each cloud at the time SLAM gave it on the robot.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.slam_builtin import recorder as rec_mod
from src.slam_builtin.recorder import SlamRecorder


def _pcd(xyz: np.ndarray, *, stamp_ns=None, times=None) -> bytes:
    """A binary PCD as ``viam:agibot:x2-lidar`` sends it: x y z intensity time."""
    n = len(xyz)
    t = np.zeros(n) if times is None else np.asarray(times)
    body = np.column_stack([xyz, np.full(n, 7.0), t]).astype("<f4").tobytes()
    head = "" if stamp_ns is None else f"# stamp_ns {stamp_ns}\n"
    head += (
        "VERSION .7\nFIELDS x y z intensity time\nSIZE 4 4 4 4 4\n"
        "TYPE F F F F F\nCOUNT 1 1 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    return head.encode() + body


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_the_recorder_keeps_each_reading_and_where_each_cloud_starts(tmp_path):
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidars": [{"name": "chest lidar", "x": 0.1, "z": 0.98}]}
    )
    r = SlamRecorder(str(tmp_path), config=cfg)
    a = _pcd(np.ones((5, 3)), stamp_ns=1)
    b = _pcd(np.zeros((9, 3)))
    r.cloud(
        "chest lidar",
        a,
        sent=10.0,
        got=10.2,
        got_wall=99.0,
        captured=10.05,
        lidar=cfg.lidars[0],
    )
    r.cloud("chest lidar", b, sent=10.3, got=10.4, captured=None, lidar=cfg.lidars[0])
    reading = conv.OdomReading(
        vx=0.2,
        vy=0.0,
        vtheta=0.1,
        pose=conv.Pose2D(1.0, 2.0, 0.3),
        roll=0.01,
        pitch=0.08,
    )
    r.odom(10.1, reading)
    r.odom(10.15, conv.OdomReading(vx=0.1, vy=0.0, vtheta=math.nan))
    r.lean(
        10.1, SimpleNamespace(x=0.1, y=0.2, z=9.8), SimpleNamespace(x=1.0, y=2.0, z=3.0)
    )
    r.used(10.5, 10.05)
    r.pose(10.6, (conv.Pose2D(1.0, 2.0, 0.3), 10.1, 10.55, 4))
    r.close()

    folder = r.dir
    assert folder.parent == tmp_path
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["format"] == "nav-stack-recording" and meta["version"] == 1
    assert meta["config"]["lidars"][0]["name"] == "chest lidar"
    # The lidar's settings as SLAM had them, under a file name with no spaces.
    lidar = meta["lidars"]["chest lidar"]
    assert lidar["file"] == "chest_lidar" and lidar["settings"]["x"] == pytest.approx(
        0.1
    )
    index = _rows(folder / "lidar-chest_lidar.jsonl")
    blob = (folder / "lidar-chest_lidar.pcds").read_bytes()
    assert [blob[i["offset"] : i["offset"] + i["bytes"]] for i in index] == [a, b]
    assert index[0]["sent"] == 10.0 and index[0]["captured"] == 10.05
    assert index[0]["got_wall"] == 99.0 and index[1]["captured"] is None
    odom = _rows(folder / "odom.jsonl")
    assert odom[0]["x"] == 1.0 and odom[0]["theta"] == 0.3 and odom[0]["pitch"] == 0.08
    # What is not a number is written as nothing.
    assert odom[1]["x"] is None and odom[1]["vtheta"] is None
    assert _rows(folder / "lean.jsonl")[0]["gyro_deg_s"] == [1.0, 2.0, 3.0]
    assert _rows(folder / "used.jsonl") == [{"t": 10.5, "captured": 10.05}]
    pose = _rows(folder / "pose.jsonl")[0]
    assert (pose["x"], pose["odom_at"], pose["generation"]) == (1.0, 10.1, 4)
    status = r.status()
    assert status["recorded"] == {
        "cloud": 2,
        "odom": 2,
        "lean": 1,
        "used": 1,
        "pose": 1,
    }
    assert status["stopped"] is None and status["bytes"] > len(blob)
    # Closed: no longer recording, and later readings are left out.
    assert status["active"] is False
    r.odom(11.0, reading)
    assert r.status()["recorded"]["odom"] == 2

    # Each start gets its own folder.
    again = SlamRecorder(str(tmp_path))
    again.close()
    assert again.dir != folder and again.dir.parent == tmp_path


def test_recording_stops_at_its_size_limit_and_when_the_disk_is_low(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(SlamRecorder, "CHECK_S", 0.0)
    logs = []
    r = SlamRecorder(str(tmp_path / "a"), max_gb=2e-6, log=logs.append)  # 2 kB
    for i in range(20):
        r.cloud("l", b"x" * 500, sent=i, got=i)
    r.close()
    status = r.status()
    assert "record_max_gb" in status["stopped"]
    assert status["recorded"]["cloud"] < 20
    assert any("recording stopped" in m for m in logs)

    monkeypatch.setattr(
        rec_mod.shutil, "disk_usage", lambda _p: SimpleNamespace(free=int(1e9))
    )
    r = SlamRecorder(str(tmp_path / "b"), min_free_gb=5.0)
    r.odom(1.0, conv.OdomReading(vx=0.0, vy=0.0, vtheta=0.0))
    r.odom(2.0, conv.OdomReading(vx=0.0, vy=0.0, vtheta=0.0))
    r.close()
    assert "record_min_free_gb" in r.status()["stopped"]
    assert r.status()["recorded"] == {"odom": 1}


def test_a_writer_that_falls_behind_drops_readings_and_counts_them(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(SlamRecorder, "QUEUE", 2)
    gate = threading.Event()
    real = SlamRecorder._write

    def slow(self, kind, item):
        gate.wait(5.0)
        return real(self, kind, item)

    monkeypatch.setattr(SlamRecorder, "_write", slow)
    r = SlamRecorder(str(tmp_path))
    began = time.monotonic()
    for i in range(50):
        r.odom(float(i), conv.OdomReading(vx=0.0, vy=0.0, vtheta=0.0))
    # Nothing waited on the writer.
    assert time.monotonic() - began < 0.5
    gate.set()
    r.close()
    status = r.status()
    assert status["dropped"]["odom"] >= 45
    assert status["recorded"]["odom"] + status["dropped"]["odom"] == 50


def test_record_settings():
    base = {"base": "b", "lidar": "l"}
    cfg = SlamConfig.from_dict(base)
    # Off unless asked for, into ``recordings`` beside the maps.
    assert cfg.record is False and cfg.record_dir is None
    assert cfg.recordings_dir() == "/root/.viam/nav-stack/recordings"
    assert (cfg.record_max_gb, cfg.record_min_free_gb) == (20.0, 5.0)
    assert SlamConfig.from_dict({**base, "record": True}).record is True
    assert (
        SlamConfig.from_dict({**base, "maps_dir": "/data/maps/"}).recordings_dir()
        == "/data/recordings"
    )
    cfg = SlamConfig.from_dict(
        {
            **base,
            "record_dir": " /root/rec ",
            "record_max_gb": 3,
            "record_min_free_gb": 0,
        }
    )
    assert (cfg.record_dir, cfg.record_max_gb, cfg.record_min_free_gb) == (
        "/root/rec",
        3.0,
        0.0,
    )
    assert SlamConfig.from_dict({**base, "record_dir": ""}).record_dir is None
    assert (
        SlamConfig.from_dict({**base, "record_dir": "/x/rec"}).recordings_dir()
        == "/x/rec"
    )
    for bad in ({"record_dir": 3}, {"record_max_gb": 0}, {"record_min_free_gb": -1}):
        with pytest.raises(ValueError):
            SlamConfig.from_dict({**base, **bad})


def _sensors(tmp_path, **extra):
    from src.slam_builtin.io_sensors import BuiltinSensors

    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "shm_name": "",
            "lidars": [{"name": "l", "crop_in_driver": False}],
            **extra,
        }
    )
    loop = asyncio.new_event_loop()
    recorder = SlamRecorder(str(tmp_path), config=cfg)
    s = BuiltinSensors(
        cfg=cfg,
        cameras={"l": MagicMock()},
        movement_sensor=None,
        heading_sensor=None,
        shm_lidar=None,
        loop=loop,
        recorder=recorder,
    )
    return s, cfg.lidars[0], loop, recorder


def test_the_sensors_record_each_cloud_odometry_reading_and_lean_as_read(tmp_path):
    s, lidar, loop, recorder = _sensors(tmp_path)
    try:
        first_point = time.time() - 0.12
        raw = _pcd(
            np.random.default_rng(0).uniform(-3, 3, (300, 3)),
            stamp_ns=int(first_point * 1e9),
        )
        cam = MagicMock()
        cam.get_point_cloud = AsyncMock(return_value=(raw, "pointcloud/pcd"))
        scan = loop.run_until_complete(s._read_lidar_scan_grpc(cam, lidar))  # noqa: SLF001
        s._record_sample(
            conv.OdomReading(vx=0.3, vy=0.0, vtheta=0.2, roll=0.0, pitch=0.05), 5.0
        )  # noqa: SLF001
        s._lean_sensor = MagicMock()  # noqa: SLF001
        s._lean_sensor.get_linear_acceleration = AsyncMock(
            return_value=SimpleNamespace(x=0.0, y=0.0, z=9.8)
        )  # noqa: SLF001
        s._lean_sensor.get_angular_velocity = AsyncMock(
            return_value=SimpleNamespace(x=0.0, y=0.0, z=10.0)
        )  # noqa: SLF001
        loop.run_until_complete(s._read_lean_safely())  # noqa: SLF001
    finally:
        s.close()
        loop.close()
    assert s.recorder is None  # closed with the sensors
    folder = recorder.dir
    row = _rows(folder / "lidar-l.jsonl")[0]
    assert row["captured"] == pytest.approx(scan.captured_at)
    assert row["got"] - row["sent"] >= 0.0
    blob = (folder / "lidar-l.pcds").read_bytes()
    assert blob == raw
    odom = _rows(folder / "odom.jsonl")[0]
    assert (odom["t"], odom["vx"], odom["pitch"]) == (5.0, 0.3, 0.05)
    assert odom["yaw_integrated"] == 0.0
    assert _rows(folder / "lean.jsonl")[0]["gyro_deg_s"] == [0.0, 0.0, 10.0]


def test_slam_s_process_link_records_the_scans_the_engine_took_and_its_pose(tmp_path):
    from src.slam_builtin.process_host import RemoteEngine

    recorder = SlamRecorder(str(tmp_path))
    scan = conv.LaserScan2D(
        ranges=np.ones(8),
        angle_min=-math.pi,
        angle_increment=math.pi / 4,
        range_min=0.1,
        range_max=10.0,
    )
    sensors = SimpleNamespace(
        recorder=recorder,
        get_scan=lambda max_age_s, fresh: scan,
        scan_age_s=lambda: 0.02,
        scan_captured_at=lambda: 41.5,
        mapping_frames=lambda: [],
    )
    engine = RemoteEngine.__new__(RemoteEngine)
    engine._sensors = sensors  # noqa: SLF001
    engine._last_scan = None  # noqa: SLF001
    msg: dict = {}
    assert engine._scan_answer(msg, 1.0) == "new"  # noqa: SLF001
    assert engine._scan_answer({}, 1.0) == "same"  # noqa: SLF001
    assert msg["scan_captured_at"] == 41.5

    class _Conn:
        def __init__(self, msgs):
            self.msgs = list(msgs)

        def recv(self):
            if not self.msgs:
                raise EOFError
            return self.msgs.pop(0)

    engine._track = MagicMock()  # noqa: SLF001
    engine._conn = None  # noqa: SLF001
    engine._closed = threading.Event()  # noqa: SLF001
    engine._started = False  # noqa: SLF001
    engine._pending = {}  # noqa: SLF001
    anchor = (conv.Pose2D(3.0, 4.0, 0.5), 41.6, 41.7, 2)
    engine._read(_Conn([("anchor", anchor)]), None)  # noqa: SLF001
    recorder.close()
    assert [r["captured"] for r in _rows(recorder.dir / "used.jsonl")] == [41.5]
    pose = _rows(recorder.dir / "pose.jsonl")
    assert [(p["x"], p["y"], p["odom_at"]) for p in pose] == [(3.0, 4.0, 41.6)]


# --- replaying a recording --------------------------------------------------------

MOUNT = {"x": 0.1, "y": 0.0, "z": 1.0, "theta": 0.05, "pitch": 0.08, "roll": -0.03}


def _room_cloud(pose: conv.Pose2D, rng) -> np.ndarray:
    """A 6 x 4 m room's walls, 0.2-2.2 m tall, seen from ``pose``, in the lidar's frame."""
    pts = []
    for x in np.arange(-3.0, 3.01, 0.05):
        pts += [(x, -2.0), (x, 2.0)]
    for y in np.arange(-2.0, 2.01, 0.05):
        pts += [(-3.0, y), (3.0, y)]
    wall = np.array(pts)
    z = rng.uniform(0.2, 2.2, len(wall))
    world = np.column_stack([wall, z])
    # world -> base_link
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    dx, dy = world[:, 0] - pose.x, world[:, 1] - pose.y
    base = np.column_stack([c * dx + s * dy, -s * dx + c * dy, world[:, 2]])
    # base_link -> lidar
    rot = conv._mount_rotation(MOUNT["theta"], MOUNT["pitch"], MOUNT["roll"])  # noqa: SLF001
    lidar = (base - [MOUNT["x"], MOUNT["y"], MOUNT["z"]]) @ rot
    # A forward-facing 100-degree lidar.
    ang = np.arctan2(lidar[:, 1], lidar[:, 0])
    return lidar[np.abs(ang) < math.radians(50)]


def _drive(tmp_path, seconds=8.0):
    """A recording of a robot turning slowly in place at 0.15 rad/s, as the module would write it."""
    cfg = SlamConfig.from_dict({"base": "b", "lidars": [{"name": "chest", **MOUNT}]})
    lidar = cfg.lidars[0]
    rng = np.random.default_rng(1)
    r = SlamRecorder(str(tmp_path / "robot"), config=cfg)
    t0 = r.started_mono
    shift = time.time() - time.monotonic()
    w = 0.15
    for k in range(int(seconds * 20)):
        t = t0 + k / 20.0
        yaw = w * (t - t0)
        r.odom(
            t,
            conv.OdomReading(
                vx=0.0,
                vy=0.0,
                vtheta=w,
                pose=conv.Pose2D(0.0, 0.0, yaw),
                roll=0.0,
                pitch=0.0,
            ),
        )
    for k in range(int(seconds * 10)):
        captured = t0 + k / 10.0
        yaw = w * (captured - t0)
        xyz = _room_cloud(conv.Pose2D(0.0, 0.0, yaw), rng)
        raw = _pcd(xyz, stamp_ns=int((captured + shift) * 1e9))
        # Asked for 0.15 s after it was measured; SLAM timed it by its stamp.
        r.cloud(
            "chest",
            raw,
            sent=captured + 0.15,
            got=captured + 0.17,
            captured=captured,
            lidar=lidar,
        )
        r.pose(
            captured + 0.2, (conv.Pose2D(0.0, 0.0, yaw), captured, captured + 0.2, 1)
        )
    r.close()
    return r


def test_a_recording_becomes_a_run_the_replay_harness_reads(tmp_path):
    from tools.navstack_recording import convert
    from tools.vision_eval import lilocbench as lb

    r = _drive(tmp_path)
    summary = convert(r.dir, tmp_path / "data", name="drive")
    assert summary["clouds"] == 80 and summary["clouds_with_capture_stamp"] == 80
    assert summary["reference"] == "slam_live" and summary["lean"] == 160
    seq = lb.LilocSequence(tmp_path / "data", "drive")
    seq.lidars = (lb.LIDAR3D,)
    # Each cloud at the time SLAM gave it (its capture stamp), on the wall clock.
    meta = json.loads((r.dir / "meta.json").read_text())
    shift = meta["started_wall"] - meta["started_mono"]
    stamps = seq.scan_stamps()
    np.testing.assert_allclose(
        stamps - shift, r.started_mono + np.arange(80) / 10.0, atol=1e-6
    )
    # The mount comes back as SLAM had it.
    cloud = seq._load_cloud()  # noqa: SLF001
    for k in ("x", "y", "z", "theta", "pitch", "roll"):
        assert getattr(cloud, k) == pytest.approx(MOUNT[k], abs=1e-9)
    t, poses, twists = seq.odometry()
    assert len(t) == 160 and twists[0, 2] == pytest.approx(0.15)
    assert poses[-1, 2] == pytest.approx(0.15 * 159 / 20.0)
    # A scan from the run, 4 s in: every return lands on the room's walls.
    scan, taken = seq.scan_before(float(stamps[40]) + 0.01)
    assert taken == stamps[40]
    ranges = np.asarray(scan.ranges)
    angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
    ok = np.isfinite(ranges)
    assert ok.sum() > 20
    yaw = 0.15 * 4.0
    ex = np.cos(yaw + angles[ok]) * ranges[ok]
    ey = np.sin(yaw + angles[ok]) * ranges[ok]
    off_wall = np.minimum(np.abs(np.abs(ex) - 3.0), np.abs(np.abs(ey) - 2.0))
    assert off_wall.max() < 0.06
    assert seq.gt_pose(float(stamps[40])).theta == pytest.approx(0.15 * 4.0, abs=1e-3)


def test_replaying_a_recording_follows_the_robot(tmp_path):
    from tools.navstack_recording import convert
    from tools.vision_eval import lilocbench as lb
    from tools.vision_eval.replay import replay_mapping

    r = _drive(tmp_path, seconds=6.0)
    convert(r.dir, tmp_path / "data", name="drive")
    seq = lb.LilocSequence(tmp_path / "data", "drive")
    seq.lidars = (lb.LIDAR3D,)
    result = replay_mapping(seq, log=lambda *_: None)
    est, truth = result.live.est, result.live.truth
    assert len(est) > 20
    turned = np.unwrap(est[:, 2])
    assert turned[-1] - turned[0] == pytest.approx(truth[-1, 2] - truth[0, 2], abs=0.05)
    assert np.hypot(*(est[-1, :2] - est[0, :2])) < 0.1


# --- turning recording on and off ---------------------------------------------------


def _service(tmp_path, **extra):
    from src.models.slam import SlamService

    svc = SlamService.__new__(SlamService)
    svc._record_choice = None  # noqa: SLF001
    svc._record_cfg = None  # noqa: SLF001
    svc._last_recording = None  # noqa: SLF001
    svc._cfg = SlamConfig.from_dict(  # noqa: SLF001
        {"base": "b", "lidar": "l", "record_dir": str(tmp_path), **extra}
    )
    svc._builtin_sensors = SimpleNamespace(recorder=None)  # noqa: SLF001
    return svc


def test_record_start_and_stop_turn_recording_on_and_off(tmp_path):
    svc = _service(tmp_path)
    sensors = svc._builtin_sensors  # noqa: SLF001
    assert svc._recording_status() == {"active": False}  # noqa: SLF001

    started = asyncio.run(svc._cmd_record_start({}))  # noqa: SLF001
    recorder = sensors.recorder
    assert recorder is not None and started["recording"]["active"] is True
    assert started["recording"]["dir"].startswith(str(tmp_path))
    # Starting again keeps the same recording.
    asyncio.run(svc._cmd_record_start({}))  # noqa: SLF001
    assert sensors.recorder is recorder
    recorder.odom(1.0, conv.OdomReading(vx=0.1, vy=0.0, vtheta=0.0))

    stopped = asyncio.run(svc._cmd_record_stop({}))  # noqa: SLF001
    assert sensors.recorder is None
    assert stopped["recording"]["active"] is False
    assert stopped["recording"]["dir"] == str(recorder.dir)
    assert stopped["recording"]["recorded"] == {"odom": 1}
    assert (recorder.dir / "odom.jsonl").is_file()
    # get_status keeps showing the last recording.
    assert svc._recording_status()["dir"] == str(recorder.dir)  # noqa: SLF001
    # Stopping when nothing records is fine.
    assert asyncio.run(svc._cmd_record_stop({}))["recording"]["active"] is False  # noqa: SLF001


def test_a_config_change_keeps_what_record_start_or_stop_chose_until_record_changes(
    tmp_path,
):
    svc = _service(tmp_path)
    off = SlamConfig.from_dict({"base": "b", "lidar": "l"})
    on = SlamConfig.from_dict({"base": "b", "lidar": "l", "record": True})
    want = svc._want_recording  # noqa: SLF001
    # The config decides at first.
    assert want(off) is False
    # record_start holds across a config change that leaves ``record`` alone...
    svc._record_choice = True  # noqa: SLF001
    assert want(off) is True
    # ...until ``record`` changes: then the config decides again.
    assert want(on) is True and svc._record_choice is None  # noqa: SLF001
    svc._record_choice = False  # noqa: SLF001  (record_stop)
    assert want(on) is False
    assert want(off) is False and svc._record_choice is None  # noqa: SLF001
    assert want(on) is True
    # A module restart is a new service: the config alone decides.
    assert _service(tmp_path)._want_recording(on) is True  # noqa: SLF001
    assert _service(tmp_path)._want_recording(off) is False  # noqa: SLF001


def test_settings_holding_objects_that_cannot_be_copied_still_record(tmp_path):
    # On an AgiBot X2 the live SLAM config held an asyncio task, and copying
    # the settings for meta.json ("cannot pickle '_asyncio.Task'") stopped
    # record_start.
    cfg = SlamConfig.from_dict({"base": "b", "lidars": [{"name": "l"}]})
    cfg.slam_params = {"task": threading.Lock(), "n": 3}
    cfg.lidars[0].self_filter = threading.Lock()
    r = SlamRecorder(str(tmp_path), config=cfg)
    r.cloud("l", _pcd(np.ones((3, 3))), sent=1.0, got=1.1, lidar=cfg.lidars[0])
    r.close()
    meta = json.loads((r.dir / "meta.json").read_text())
    assert meta["config"]["slam_params"]["n"] == 3
    assert "lock" in meta["config"]["slam_params"]["task"]
    assert meta["lidars"]["l"]["settings"]["name"] == "l"
    assert r.status()["recorded"] == {"cloud": 1}
