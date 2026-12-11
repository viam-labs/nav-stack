"""SLAM's engine in its own process.

The module keeps the sensors and works out navigation's pose itself from the
child's last pose and its own odometry (``PoseTrack``); the child's engine
reads what the module sends (``FedSensors``); ``RemoteEngine`` stands in for
the engine in the module.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from src.config import MODE_MAPPING, SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import BuiltinSlamEngine
from src.slam_builtin.fed_sensors import FedSensors
from src.slam_builtin.process_host import PoseTrack, RemoteEngine


def _reading(x: float, y: float, theta: float) -> conv.OdomReading:
    return conv.OdomReading(vx=0.0, vy=0.0, vtheta=0.0, pose=conv.Pose2D(x, y, theta))


def _track() -> PoseTrack:
    return PoseTrack(
        ahead_max_s=BuiltinSlamEngine._POSE_AHEAD_MAX_S,
        ahead_m_s=BuiltinSlamEngine._POSE_AHEAD_M_S,
        ahead_rad_s=BuiltinSlamEngine._POSE_AHEAD_RAD_S,
    )


# -- the pose in the module -------------------------------------------------------


def test_the_pose_now_is_slam_s_pose_plus_odometry_since_its_reading():
    track = _track()
    now = time.monotonic()
    # Odometry facing +y; SLAM's pose (facing +y in the map) goes with the
    # reading at now - 0.9.
    track.add_odom(now - 0.9, _reading(1.0, 2.0, math.pi / 2))
    track.add_odom(now - 0.6, _reading(1.0, 2.2, math.pi / 2))
    track.add_odom(now - 0.3, _reading(1.0, 2.4, math.pi / 2 + 0.2))
    track.set_anchor((conv.Pose2D(5.0, 5.0, math.pi / 2), now - 0.9, now - 0.85, 3))

    pose = track.get_pose_now()
    # 0.4 m ahead along +y and a 0.2 rad turn.
    assert (pose.x, pose.y, pose.theta) == pytest.approx((5.0, 5.4, math.pi / 2 + 0.2))
    assert track.get_pose() == conv.Pose2D(5.0, 5.0, math.pi / 2)
    assert track.pose_now_age_s() == pytest.approx(0.3, abs=0.02)

    # Halfway between two readings, and back before SLAM's reading.
    at = track.get_pose_now_at(now - 0.75)
    assert (at.x, at.y) == pytest.approx((5.0, 5.1))
    assert track.get_pose_now_at(now - 0.9) == conv.Pose2D(5.0, 5.0, math.pi / 2)
    assert track.get_pose_at(now - 0.3) == track.get_pose()  # after SLAM's reading
    assert track.get_pose_now_at(now - 10.0) is None  # before the history


def test_the_pose_at_a_past_time_undoes_odometry_since():
    track = _track()
    now = time.monotonic()
    track.add_odom(now - 0.4, _reading(0.0, 0.0, 0.0))
    track.add_odom(now - 0.2, _reading(0.3, 0.0, 0.0))
    track.set_anchor((conv.Pose2D(2.0, 1.0, 0.0), now - 0.2, now - 0.2, 0))
    back = track.get_pose_at(now - 0.4)
    assert (back.x, back.y) == pytest.approx((1.7, 1.0))


def test_odometry_it_cannot_have_made_is_not_added():
    track = _track()
    now = time.monotonic()
    track.add_odom(now - 0.2, _reading(0.0, 0.0, 0.0))
    track.add_odom(now - 0.1, _reading(3.0, 0.0, 0.0))  # 3 m in 0.1 s
    track.set_anchor((conv.Pose2D(1.0, 1.0, 0.0), now - 0.2, now - 0.2, 0))
    assert track.get_pose_now() == conv.Pose2D(1.0, 1.0, 0.0)


def test_the_pose_age_falls_back_to_slam_s_last_turn():
    track = _track()
    assert track.pose_now_age_s() is None
    track.set_anchor((conv.Pose2D(0.0, 0.0, 0.0), None, time.monotonic() - 1.5, 0))
    assert track.pose_now_age_s() == pytest.approx(1.5, abs=0.05)


# -- the sensors in the child -----------------------------------------------------


def _scan(ranges=1.0) -> conv.LaserScan2D:
    return conv.LaserScan2D(
        ranges=np.full(8, ranges),
        angle_min=-math.pi,
        angle_increment=math.pi / 4,
    )


def test_fed_scans_read_like_the_module_s_sensors():
    fed = FedSensors()
    assert fed.get_scan(fresh=True) is None
    now = time.monotonic()
    scan = _scan()
    fed.feed({"scan": scan, "scan_first_seen_at": now, "scan_captured_at": now - 0.05})
    first = fed.get_scan(max_age_s=0.5, fresh=True)
    assert first is scan and fed.get_scan(max_age_s=0.5, fresh=True) is first
    assert fed.scan_captured_at() == pytest.approx(now - 0.05)
    # Too old for a fresh read; any other read still gets it.
    fed.feed({"scan": scan, "scan_first_seen_at": now - 1.0, "scan_captured_at": now})
    assert fed.get_scan(max_age_s=0.5, fresh=True) is None
    assert fed.get_scan(max_age_s=0.5) is scan
    assert fed.scan_age_s() == pytest.approx(1.0, abs=0.05)


def test_fed_odometry_is_returned_once_and_remembers_when_it_was_taken():
    fed = FedSensors()
    assert fed.get_odom() is None and fed.odom_taken_at() is None
    fed.feed({"odom": [(10.0, _reading(0.0, 0.0, 0.0))]})
    assert fed.get_odom() is not None
    assert fed.get_odom() is None
    assert fed.odom_taken_at() == 10.0
    fed.feed(
        {"odom": [(10.1, _reading(0.2, 0.0, 0.0)), (10.2, _reading(0.4, 0.0, 0.0))]}
    )
    motion, when, span = fed.odom_motion_since_taken()
    assert motion.x == pytest.approx(0.4) and when == 10.2
    assert span == pytest.approx(0.2)
    assert fed.odom_motion_since_taken(10.15)[0].x == pytest.approx(0.3)


# -- the engine in its own process ----------------------------------------------


class _Room:
    """A 6 x 4 m room the robot drives across at 0.2 m/s, as sensors would see it."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        walls = []
        for x in np.arange(-3.0, 3.0, 0.03):
            walls += [(x, -2.0), (x, 2.0)]
        for y in np.arange(-2.0, 2.0, 0.03):
            walls += [(-3.0, y), (3.0, y)]
        walls += [(1.0 + 0.03 * i, 0.8) for i in range(20)]  # a cabinet
        self.walls = np.asarray(walls)
        self._scan = None
        self._scan_at = -1.0
        self._lock = threading.Lock()

    def x(self) -> float:
        return min(1.5, 0.2 * (time.monotonic() - self.t0)) - 1.5

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        del max_age_s, fresh
        now = time.monotonic()
        with self._lock:
            if now - self._scan_at >= 0.1:
                pts = self.walls - np.array([self.x(), 0.0])
                self._scan = conv.points_to_scan(pts)
                self._scan_at = now
            return self._scan

    def scan_captured_at(self) -> float:
        return self._scan_at

    def scan_age_s(self) -> float:
        return max(0.0, time.monotonic() - self._scan_at)

    def mapping_frames(self) -> list:
        return []

    def get_odom(self):
        return conv.OdomReading(
            vx=0.2, vy=0.0, vtheta=0.0, pose=conv.Pose2D(self.x(), 0.0, 0.0)
        )


@pytest.fixture
def remote(tmp_path):
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    store = MapStore(str(tmp_path))
    handle = store.get_or_create_map("room")
    store.set_active_map("room")
    room = _Room()
    logs: list = []
    engine = RemoteEngine(cfg, room, store, logger=logs.append, rate_hz=10.0)
    engine.configure_mode(MODE_MAPPING, handle.root)
    engine.start()
    try:
        yield engine, room, logs
    finally:
        engine.stop()


def _wait_for(cond, timeout_s: float = 20.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_the_engine_maps_in_its_own_process_and_the_pose_follows_the_robot(remote):
    engine, room, _logs = remote
    assert _wait_for(lambda: engine.diagnostics()["tick_timing"]["turns"] >= 15)
    assert engine.diagnostics()["running"]
    # The pose moves with the robot: over a second, as far as odometry says.
    x0, pose0 = room.x(), engine.get_pose_now()
    time.sleep(1.0)
    x1, pose1 = room.x(), engine.get_pose_now()
    assert pose1.x - pose0.x == pytest.approx(x1 - x0, abs=0.05)
    assert abs(pose1.y) < 0.1 and abs(pose1.theta) < 0.05
    assert engine.pose_now_age_s() < 0.5
    grid = engine.get_map()
    assert grid is not None and (np.asarray(grid["grid"]) == 100).any()


def test_hooks_come_back_from_the_engine_s_process(remote):
    engine, _room, _logs = remote
    outcomes: list = []
    engine.set_match_outcome_hook(outcomes.append)
    assert _wait_for(lambda: len(outcomes) >= 2)
    assert isinstance(outcomes[0], dict)


def test_a_map_read_again_within_a_second_is_not_sent_again(remote):
    engine, _room, _logs = remote
    assert _wait_for(lambda: engine.get_map() is not None)
    sent = []
    real = engine._call  # noqa: SLF001

    def counting(name, *args, **kwargs):
        sent.append(name)
        return real(name, *args, **kwargs)

    engine._call = counting  # noqa: SLF001
    engine.get_map()
    engine.get_map()
    assert sent.count("get_map") <= 1


def test_the_engine_s_process_is_started_again_if_it_dies(remote):
    engine, _room, logs = remote
    assert _wait_for(lambda: engine.diagnostics()["tick_timing"]["turns"] >= 5)
    engine._proc.kill()  # noqa: SLF001
    assert _wait_for(lambda: engine.restarts == 1)
    # Running again, on the same map and mode.
    assert _wait_for(lambda: engine.diagnostics()["running"])
    assert engine.diagnostics()["mode"] == MODE_MAPPING
    assert any("exited" in m for m in logs)


def test_the_engine_s_process_comes_back_each_time_it_is_killed(remote):
    # The thread that sends odometry runs throughout. It once sent on a new
    # child's connection before the settings did, and that child exited.
    engine, _room, logs = remote
    for n in (1, 2, 3):
        assert _wait_for(lambda: engine.diagnostics()["tick_timing"]["turns"] >= 3)
        engine._proc.kill()  # noqa: SLF001
        assert _wait_for(lambda n=n: engine.restarts >= n)
        assert _wait_for(lambda: "SLAM process running again" in " ".join(logs[-4:]))
    assert engine.restarts == 3
    assert not any("restart failed" in m for m in logs)


def test_stopping_ends_the_engine_s_process(tmp_path):
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    engine = RemoteEngine(cfg, _Room(), MapStore(str(tmp_path)), rate_hz=10.0)
    proc = engine._proc  # noqa: SLF001
    assert proc.poll() is None
    engine.stop()
    assert proc.poll() is not None
    # Calls after the end say so instead of hanging.
    with pytest.raises(RuntimeError):
        engine.diagnostics()


# -- readings that reach the engine a little early or late -----------------------


class _TurningInPlace:
    """Pose-only odometry of a body turning at a steady rate, read up to 20 ms late."""

    def __init__(self, rate_rad_s: float, clock: dict, *, says_when: bool) -> None:
        self._rate, self._clock = rate_rad_s, clock
        self._late = [0.02, 0.0]
        self._taken = None
        if says_when:
            self.odom_taken_at = lambda: self._taken

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        return None

    def get_odom(self):
        self._late.reverse()
        self._taken = self._clock["now"] - self._late[0]
        return conv.OdomReading(
            vx=0.0,
            vy=0.0,
            vtheta=0.0,
            pose=conv.Pose2D(0.0, 0.0, self._rate * self._taken),
        )


@pytest.mark.parametrize("says_when", [True, False])
def test_a_turn_read_a_little_late_is_not_thrown_away(tmp_path, monkeypatch, says_when):
    # 110 deg/s is under the 120 deg/s a body may turn. Read 20 ms late and
    # then on time, one reading is 0.12 s after the last: 13.2 degrees, more
    # than a 0.1 s turn of the engine may carry (12). The 3x benchmark lost
    # whole maps to this with SLAM in its own process, where readings arrive
    # up to a feed period late. Measured by when the readings were taken, the
    # step is honest.
    clock = {"now": 500.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    logs: list = []
    sensors = _TurningInPlace(math.radians(110.0), clock, says_when=says_when)
    engine = BuiltinSlamEngine(
        cfg, sensors, MapStore(str(tmp_path)), logger=logs.append, rate_hz=10.0
    )
    for _ in range(12):
        engine._tick()  # noqa: SLF001
        clock["now"] += 0.1
    rejected = [m for m in logs if "rejected odom jump" in m]
    if says_when:
        assert not rejected
        # The whole turn since the first reading: 11 turns of the engine.
        turned = math.degrees(abs(conv.normalize_angle(engine.get_pose().theta)))
        expected = (110.0 * 1.1) % 360.0
        assert turned == pytest.approx(min(expected, 360.0 - expected), abs=2.5)
    else:
        # Sensors that do not say when a reading was taken: as before.
        assert rejected


def test_the_module_s_sensors_say_when_the_sampler_took_a_reading():
    import asyncio
    from unittest.mock import MagicMock

    from src.slam_builtin.io_sensors import BuiltinSensors

    cfg = SlamConfig.from_dict({"base": "b", "lidar": "front", "movement_sensor": "m"})
    sensors = BuiltinSensors(
        cfg=cfg,
        cameras={},
        movement_sensor=MagicMock(),
        heading_sensor=None,
        shm_lidar=None,
        loop=asyncio.new_event_loop(),
    )
    sensors._sampler_closed = True  # noqa: SLF001 - readings are fed by hand
    assert sensors.get_odom() is None and sensors.odom_taken_at() is None
    sensors._record_sample(_reading(0.1, 0.0, 0.0), 42.0)  # noqa: SLF001
    assert sensors.get_odom() is not None
    # Taken when the sampler read it, not when it was handed over.
    assert sensors.odom_taken_at() == 42.0
    # Nothing new: no reading, and no time for one.
    assert sensors.get_odom() is None and sensors.odom_taken_at() is None


# -- scans cross when the engine asks, and without their second copy of x and y --


def test_a_fresh_read_asks_the_module_and_takes_its_answer():
    fed = FedSensors()
    asked: list = []
    answers = iter(["new", "same", "none"])
    scan = _scan()

    def ask(seq, max_age_s):
        asked.append((seq, max_age_s))
        status = next(answers)
        now = time.monotonic()
        msg = (
            {"scan": scan, "scan_first_seen_at": now, "scan_captured_at": now}
            if status == "new"
            else {}
        )
        msg["odom"] = [(now, _reading(0.1 * seq, 0.0, 0.0))]
        fed.answer(seq, status, msg)

    fed.ask_with(ask)
    # New: the scan, and the odometry read with it.
    assert fed.get_scan(0.5, fresh=True) is scan
    assert fed.get_odom().pose.x == pytest.approx(0.1)
    # Same: the same object, so the engine does not use it twice.
    assert fed.get_scan(0.5, fresh=True) is scan
    # None: the module has no fresh scan, so neither has the engine.
    assert fed.get_scan(0.5, fresh=True) is None
    assert asked == [(1, 0.5), (2, 0.5), (3, 0.5)]
    # Any other read does not ask.
    assert fed.get_scan(0.5) is scan and len(asked) == 3
    reads = fed.scan_reads()
    assert (reads["asked"], reads["new"], reads["same"], reads["none"]) == (3, 1, 1, 1)


def test_a_late_answer_does_not_hold_the_engine_and_is_kept_for_the_next_read():
    fed = FedSensors()
    fed.SCAN_WAIT_S = 0.02
    pending: list = []
    fed.ask_with(lambda seq, age: pending.append(seq))
    began = time.monotonic()
    assert fed.get_scan(0.5, fresh=True) is None  # nothing here yet
    assert time.monotonic() - began < 0.2
    assert fed.scan_reads()["late"] == 1
    scan, now = _scan(), time.monotonic()
    fed.answer(
        pending[0],
        "new",
        {"scan": scan, "scan_first_seen_at": now, "scan_captured_at": now},
    )
    fed.ask_with(lambda seq, age: fed.answer(seq, "same", {}))
    assert fed.get_scan(0.5, fresh=True) is scan


def test_a_scan_crosses_without_its_second_copy_of_x_and_y():
    import pickle

    from src.slam_builtin.process_host import _lean_scan, restore_scans

    rng = np.random.default_rng(5)
    xyz = rng.uniform(-5.0, 5.0, size=(4000, 3))
    scan = _scan()
    scan.cloud_xyz = xyz
    scan.cloud_xy = np.ascontiguousarray(xyz[:, :2])
    other = _scan(2.0)
    other.cloud_xyz = xyz.copy()
    other.cloud_xy = rng.uniform(-5.0, 5.0, size=(4000, 2))  # not the same x and y
    full = len(pickle.dumps({"scan": scan, "frames": [("front", scan)]}))

    memo: dict = {}
    msg = {
        "scan": _lean_scan(scan, memo),
        "frames": [
            ("front", _lean_scan(scan, memo)),
            ("rear", _lean_scan(other, memo)),
        ],
    }
    assert msg["scan"] is msg["frames"][0][1]  # still one object
    assert scan.cloud_xy is not None  # the module's own scan is untouched
    sent = pickle.dumps({"scan": msg["scan"], "frames": msg["frames"][:1]})
    assert len(sent) < 0.65 * full

    got = pickle.loads(pickle.dumps(msg))
    restore_scans(got)
    assert got["scan"] is got["frames"][0][1]
    assert np.array_equal(got["scan"].cloud_xy, scan.cloud_xy)
    assert got["scan"].cloud_xy.flags.c_contiguous
    assert np.array_equal(got["scan"].cloud_xyz, xyz)
    # A scan whose x and y differ crosses whole.
    assert np.array_equal(got["frames"][1][1].cloud_xy, other.cloud_xy)


class _FastRoom(_Room):
    """A lidar with a new scan at every read (as a replay at 3x, or two lidars)."""

    def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
        del max_age_s, fresh
        with self._lock:
            pts = self.walls - np.array([self.x(), 0.0])
            self._scan = conv.points_to_scan(pts)
            self._scan_at = time.monotonic()
            return self._scan


def test_only_the_scans_the_engine_reads_are_sent(tmp_path):
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    store = MapStore(str(tmp_path))
    handle = store.get_or_create_map("room")
    store.set_active_map("room")
    engine = RemoteEngine(cfg, _FastRoom(), store, rate_hz=10.0)
    sent: list = []
    real = engine._send  # noqa: SLF001

    def counting(msg):
        if msg[0] == "scan" and msg[2] == "new":
            sent.append(time.monotonic())
        if msg[0] == "feed":
            assert "scan" not in msg[1]
        return real(msg)

    engine._send = counting  # noqa: SLF001
    try:
        engine.configure_mode(MODE_MAPPING, handle.root)
        engine.start()
        assert _wait_for(lambda: len(sent) >= 3)
        first = len(sent)
        time.sleep(2.0)
        # One per turn of the engine (10 a second), not one per reading of the
        # module's 50 a second.
        assert 12 <= len(sent) - first <= 24
        reads = engine.diagnostics()["slam_process"]
        assert reads["restarts"] == 0 and reads["scan_reads"]["new"] >= 12
        assert reads["scan_reads"]["wait_avg_ms"] < 20.0
    finally:
        engine.stop()


# -- SLAM's process starts lean, and does not outlive the module ---------------


def test_slam_s_process_loads_the_engine_and_not_the_viam_sdk():
    # Started with multiprocessing's spawn it loaded the whole module again:
    # 64 MB before it did anything, against 36.
    import subprocess
    import sys

    code = (
        "import sys, src.slam_builtin.slam_child\n"
        "heavy = ('viam', 'grpclib', 'google.protobuf', 'PIL', 'robot_body')\n"
        "print(sorted(m for m in heavy if m in sys.modules))\n"
        "print(sum(m.startswith('src.nav.control') for m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split("\n")
    assert out[0] == "[]"
    assert out[1] == "0"  # the map store, without navigation's control code


def test_the_packages_names_still_import_and_load_on_first_use():
    import subprocess
    import sys

    from src.nav import BuiltinNavHost, ViamWorldIO, map_dict_to_get_grid
    from src.slam_builtin import BuiltinSlamEngine as Engine
    from src.slam_builtin import BuiltinSlamHost, LocalizeSupervisor

    assert Engine is BuiltinSlamEngine
    assert all(
        callable(x)
        for x in (BuiltinNavHost, ViamWorldIO, map_dict_to_get_grid, BuiltinSlamHost)
    )
    assert LocalizeSupervisor.__name__ == "LocalizeSupervisor"
    import src.nav

    with pytest.raises(AttributeError):
        src.nav.no_such_name
    # Importing a part of a package does not load the rest of it.
    code = (
        "import sys, src.nav.stores.maps, src.slam_builtin.occupancy\n"
        "print('src.nav.io.viam_io' in sys.modules, 'src.slam_builtin.host' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "False False"


def test_slam_s_process_ends_when_the_module_s_process_is_killed(tmp_path):
    # viam-server can kill a module outright. The child reads the end of its
    # socket and exits, so no SLAM process is left running on the map.
    import os
    import signal
    import subprocess
    import sys

    code = f"""
import sys, time
from src.config import SlamConfig
from src.nav.stores.maps import MapStore
from src.slam_builtin.process_host import RemoteEngine

class Idle:
    def get_scan(self, max_age_s=2.0, *, fresh=False):
        return None
    def get_odom(self):
        return None

cfg = SlamConfig.from_dict({{"base": "b", "lidar": "front", "maps_dir": {str(tmp_path)!r}, "mode": "mapping"}})
engine = RemoteEngine(cfg, Idle(), MapStore({str(tmp_path)!r}), rate_hz=10.0)
engine.start()
print(engine._proc.pid, flush=True)
time.sleep(60)
"""
    module = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True
    )
    try:
        child = int(module.stdout.readline())
        os.kill(child, 0)  # running
        module.send_signal(signal.SIGKILL)
        module.wait(10)

        def gone() -> bool:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                return True
            return False

        assert _wait_for(gone, 15.0)
    finally:
        if module.poll() is None:
            module.kill()


# -- odometry goes over as the engine read it in the module's process ----------


def test_the_module_s_sensors_say_when_a_new_reading_is_waiting():
    import asyncio
    from unittest.mock import MagicMock

    from src.slam_builtin.io_sensors import BuiltinSensors

    def sensors(movement):
        cfg = SlamConfig.from_dict(
            {"base": "b", "lidar": "front", "movement_sensor": "m"}
        )
        s = BuiltinSensors(
            cfg=cfg,
            cameras={},
            movement_sensor=movement,
            heading_sensor=None,
            shm_lidar=None,
            loop=asyncio.new_event_loop(),
        )
        s._sampler_closed = True  # noqa: SLF001 - readings are fed by hand
        return s

    assert sensors(None).odom_ready() is None  # no sampler: read on the spot
    s = sensors(MagicMock())
    assert s.odom_ready() is False
    s._record_sample(_reading(0.1, 0.0, 0.0), 42.0)  # noqa: SLF001
    assert s.odom_ready() is True
    assert s.get_odom() is not None
    assert s.odom_ready() is False


class _SamplerRoom(_Room):
    """A 20 Hz odometry sampler; between its readings, a stand-in with no pose.

    As ``BuiltinSensors`` on tracer2a: ``get_odom`` with nothing new from the
    sampler hands out the IMU's reading (no pose, no wheel speed).
    """

    def __init__(self) -> None:
        super().__init__()
        self.handed: list = []
        self._next = time.monotonic()
        self._waiting = False
        self._calls_lock = threading.Lock()

    def _tick_sampler(self) -> None:
        now = time.monotonic()
        if now >= self._next:
            self._waiting = True
            self._next = now + 0.05

    def odom_ready(self):
        with self._calls_lock:
            self._tick_sampler()
            return self._waiting

    def get_odom(self):
        with self._calls_lock:
            self._tick_sampler()
            if self._waiting:
                self._waiting = False
                self.handed.append("sampler")
                return super().get_odom()
            self.handed.append("stand-in")
            return conv.OdomReading(vx=0.0, vy=0.0, vtheta=0.0)


def test_odometry_crosses_as_the_sampler_reads_it_not_its_stand_in(tmp_path):
    # tracer2a on 1.7.0-rc1: polled at 50 Hz, the module sent the IMU's
    # stand-in more often than the 20 Hz sampler's readings, and the engine
    # took it for its turn. In the module's process the engine read once a
    # turn, after the sampler had a new reading almost every time.
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    store = MapStore(str(tmp_path))
    handle = store.get_or_create_map("room")
    store.set_active_map("room")
    room = _SamplerRoom()
    engine = RemoteEngine(cfg, room, store, rate_hz=10.0)
    try:
        engine.configure_mode(MODE_MAPPING, handle.root)
        engine.start()
        assert _wait_for(lambda: engine.diagnostics()["tick_timing"]["turns"] >= 10)
        room.handed.clear()
        time.sleep(2.0)
        handed = list(room.handed)
        assert handed.count("sampler") >= 30  # about 40 in 2 s at 20 Hz
        assert handed.count("stand-in") <= 2
        # Navigation's pose moves on with the sampler's readings.
        assert engine.pose_now_age_s() < 0.2
    finally:
        engine.stop()


def test_without_a_sampler_odometry_is_read_once_a_turn(tmp_path):
    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    room = _Room()
    calls: list = []
    real = room.get_odom

    def counting():
        calls.append(time.monotonic())
        return real()

    room.get_odom = counting
    engine = RemoteEngine(cfg, room, MapStore(str(tmp_path)), rate_hz=10.0)
    try:
        engine.start()
        time.sleep(0.5)
        calls.clear()
        time.sleep(2.0)
        assert 15 <= len(calls) <= 25  # 10 a second, not the feed's 50
    finally:
        engine.stop()
