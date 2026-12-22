"""A trusted pose sensor (``movement_sensor_pose``) that stops answering.

On 2026-12-18 an X2's lidar-inertial odometry died overnight. SLAM kept
mapping without a word: the 2D lidar matcher stood in for the pose (it
walked 20 cm in minutes with the robot standing), and the clouds went
unleveled because the lean was only read along with a good odometry sample.
Now SLAM holds the pose and mapping paint, reports the sensor lost, and nav
stops until it is back.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores.maps import MapStore
from src.slam_builtin.engine import BuiltinSlamEngine

from .test_slam_builtin import _FakeSensors, _room_scan


def _junk_scan():
    n = 72
    return conv.LaserScan2D(
        ranges=np.full(n, 0.35, dtype=float),
        angle_min=-math.pi,
        angle_increment=2 * math.pi / n,
        range_min=0.1,
        range_max=10.0,
    )


def _engine(tmp_path: Path, monkeypatch, state: dict, **cfg_extra):
    import src.slam_builtin.engine as engine_mod

    cfg = SlamConfig.from_dict(
        {
            "base": "b",
            "lidar": "front",
            "maps_dir": str(tmp_path),
            "mode": "mapping",
            "movement_sensor_pose": True,
            **cfg_extra,
        }
    )
    monkeypatch.setattr(engine_mod.time, "monotonic", lambda: state["t"])

    class _Sensors(_FakeSensors):
        def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
            if state.get("junk"):
                return _junk_scan()
            return _room_scan(state["body"])

        def get_odom(self):
            p = state["odom"]
            if p is None:
                return None
            return conv.OdomReading(0.0, 0.0, 0.0, pose=p, heading_rad=p.theta)

    return BuiltinSlamEngine(cfg, _Sensors(), MapStore(str(tmp_path)), rate_hz=10.0)  # type: ignore[arg-type]


def _step(engine, state, dt=0.1):
    state["t"] += dt
    engine._tick()  # noqa: SLF001


def test_mapping_holds_paint_and_pose_while_the_pose_sensor_is_lost(
    tmp_path: Path, monkeypatch
):
    body = conv.Pose2D(0.0, 0.0, 0.0)
    state = {"t": 100.0, "body": body, "odom": body}
    engine = _engine(tmp_path, monkeypatch, state)
    _step(engine, state)
    _step(engine, state)
    painted = engine._updates  # noqa: SLF001
    assert painted >= 1
    assert engine._paint_state == "painting"  # noqa: SLF001

    # The odometry stops answering. Within its first second nothing changes.
    state["odom"] = None
    for _ in range(5):
        _step(engine, state)
    assert not engine._trusted_pose_lost  # noqa: SLF001

    for _ in range(15):
        _step(engine, state, dt=0.5)
    assert engine._trusted_pose_lost  # noqa: SLF001
    assert engine._paint_state == "held_pose_sensor_lost"  # noqa: SLF001
    # Mapping paints at most the parked one-a-second repaint before it is
    # called lost, nothing after.
    held_at = engine._updates  # noqa: SLF001
    for _ in range(10):
        _step(engine, state, dt=0.5)
    assert engine._updates == held_at  # noqa: SLF001
    # The pose holds: no 2D lidar odometry stands in for the sensor.
    assert engine.get_pose() == body
    assert engine._lo_accepts == 0  # noqa: SLF001
    assert engine.diagnostics()["paint"]["pose_sensor"] == {
        "lost": True,
        "recheck": False,
    }


def test_a_restarted_pose_sensor_does_not_move_the_pose_and_paints_once_a_scan_fits(
    tmp_path: Path, monkeypatch
):
    body = conv.Pose2D(0.0, 0.0, 0.0)
    state = {"t": 100.0, "body": body, "odom": body}
    engine = _engine(tmp_path, monkeypatch, state)
    _step(engine, state)
    state["odom"] = None
    for _ in range(6):
        _step(engine, state, dt=0.5)
    assert engine._trusted_pose_lost  # noqa: SLF001

    # Reset: the odometry starts again somewhere else in its own frame; the
    # body has not moved.
    state["odom"] = conv.Pose2D(3.0, -1.0, 0.7)
    held = engine._updates  # noqa: SLF001
    _step(engine, state, dt=2.0)
    assert not engine._trusted_pose_lost  # noqa: SLF001
    assert engine.get_pose() == body
    # The scan still lands on the map: the recheck passes.
    assert not engine._trusted_pose_recheck  # noqa: SLF001

    # It follows the restarted odometry's steps from there, and paints.
    origin = conv.Pose2D(3.0, -1.0, 0.7)
    state["odom"] = conv.compose_poses(origin, conv.Pose2D(0.3, 0.0, 0.0))
    state["body"] = conv.Pose2D(0.3, 0.0, 0.0)
    _step(engine, state, dt=1.0)
    assert engine.get_pose().x == pytest.approx(0.3)
    assert engine.get_pose().y == pytest.approx(0.0, abs=1e-9)
    assert engine._paint_state == "painting"  # noqa: SLF001
    assert engine._updates > held  # noqa: SLF001


def test_after_the_pose_sensor_returns_a_scan_that_misses_holds_paint(
    tmp_path: Path, monkeypatch
):
    body = conv.Pose2D(0.0, 0.0, 0.0)
    state = {"t": 100.0, "body": body, "odom": body}
    engine = _engine(tmp_path, monkeypatch, state)
    _step(engine, state)
    state["odom"] = None
    for _ in range(6):
        _step(engine, state, dt=0.5)
    # It comes back, but what the lidar sees does not fit the map there (the
    # body moved while the sensor was gone).
    state["odom"] = conv.Pose2D(3.0, -1.0, 0.7)
    state["junk"] = True
    held = engine._updates  # noqa: SLF001
    for _ in range(5):
        _step(engine, state, dt=2.0)
    assert engine._paint_state == "held_pose_sensor_recheck"  # noqa: SLF001
    assert engine._updates == held  # noqa: SLF001
    assert engine.diagnostics()["paint"]["pose_sensor"] == {
        "lost": False,
        "recheck": True,
    }
    # Once a scan fits, painting carries on.
    state["junk"] = False
    _step(engine, state, dt=2.0)
    assert not engine._trusted_pose_recheck  # noqa: SLF001
    state["odom"] = conv.compose_poses(
        conv.Pose2D(3.0, -1.0, 0.7), conv.Pose2D(0.3, 0.0, 0.0)
    )
    state["body"] = conv.Pose2D(0.3, 0.0, 0.0)
    _step(engine, state, dt=1.0)
    assert engine._paint_state == "painting"  # noqa: SLF001
    assert engine._updates > held  # noqa: SLF001


def test_without_a_trusted_pose_sensor_nothing_is_watched(tmp_path: Path, monkeypatch):
    import src.slam_builtin.engine as engine_mod

    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    clock = {"t": 100.0}
    monkeypatch.setattr(engine_mod.time, "monotonic", lambda: clock["t"])
    engine = BuiltinSlamEngine(
        cfg,
        _FakeSensors(scan=_room_scan(conv.Pose2D(0, 0, 0)), odom=None),
        MapStore(str(tmp_path)),
        rate_hz=10.0,
    )  # type: ignore[arg-type]
    for _ in range(10):
        clock["t"] += 0.5
        engine._tick()  # noqa: SLF001
    assert not engine._trusted_pose_lost  # noqa: SLF001
    assert engine.trusted_pose_state() is None
    assert engine._paint_state != "held_pose_sensor_lost"  # noqa: SLF001


# -- the sampler: the lean without odometry, and the sensor's status ---------


class _Vec:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _LeanImu:
    """The X2 lidar's IMU, standing: gravity in its axes with a ~5 degree lean."""

    def __init__(self):
        self.reads = 0

    async def get_linear_acceleration(self, **_kw):
        self.reads += 1
        from .test_lean_sensor import X2_LIDAR_IMU

        return _Vec(*X2_LIDAR_IMU)

    async def get_angular_velocity(self, **_kw):
        return _Vec(0.0, 0.0, 0.0)


class _DeadOdom:
    """Lidar-inertial odometry that has gone stale: every read raises."""

    def __init__(self, dead=True):
        self.dead = dead

    async def read(self):
        if self.dead:
            raise RuntimeError("lio is stale: no registered lidar sweep for over 2.0s")
        return conv.OdomReading(0.0, 0.0, 0.0, pose=conv.Pose2D(0.0, 0.0, 0.0))

    def want_lean(self):
        pass


def _sampler(odom, **cfg_extra):
    from src.slam_builtin.io_sensors import BuiltinSensors

    from .test_lean_sensor import _x2_cfg

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    cfg = _x2_cfg(odom_sample_hz=50.0, **cfg_extra)
    logs = []
    sensors = BuiltinSensors(
        cfg=cfg,
        cameras={},
        movement_sensor=object(),
        heading_sensor=None,
        shm_lidar=None,
        loop=loop,
        odom_reader=odom,
        lean_sensor=_LeanImu(),
        logger=logs.append,
    )

    def close():
        sensors.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()

    return sensors, logs, close


def test_clouds_are_leveled_while_the_odometry_fails():
    sensors, _logs, close = _sampler(_DeadOdom())
    try:
        sensors.get_odom()  # starts the sampler
        time.sleep(0.4)
        sensors._ask_for_lean()  # noqa: SLF001
        lean = sensors.lean_now()
        debug = sensors.lean_debug()
    finally:
        close()
    assert sensors._odom_reads == 0  # noqa: SLF001
    assert lean is not None
    assert math.degrees(lean[1]) == pytest.approx(5.29, abs=0.05)
    assert debug["leveling"] is True and debug["reads"] >= 5


def test_a_lost_pose_sensor_is_reported_and_logged_once_each_way():
    odom = _DeadOdom()
    sensors, logs, close = _sampler(odom, movement_sensor_pose=True)
    try:
        sensors.get_odom()
        time.sleep(1.5)
        status = sensors.pose_sensor_status()
        assert status["state"] == "lost"
        assert "lio is stale" in status["error"]
        assert status["losses"] == 1
        odom.dead = False
        time.sleep(0.3)
        back = sensors.pose_sensor_status()
    finally:
        close()
    assert back["state"] == "ok"
    lost_logs = [m for m in logs if "stopped answering" in m]
    back_logs = [m for m in logs if "answering again" in m]
    assert len(lost_logs) == 1 and len(back_logs) == 1


def test_no_pose_sensor_status_without_movement_sensor_pose():
    sensors, _logs, close = _sampler(_DeadOdom())
    try:
        assert sensors.pose_sensor_status() is None
    finally:
        close()


# -- nav: stop while it is lost, fail if it stays lost ----------------------


def test_nav_holds_for_a_lost_pose_sensor_then_fails(monkeypatch):
    from src.nav.control import loc_hold_tick as lht
    from src.nav.control.goal_episode import GoalEpisode

    clock = {"t": 50.0}
    monkeypatch.setattr(lht, "_mono", lambda: clock["t"])
    calls = {"stop": 0}
    status = {}
    hold = {
        "status": "pose_sensor_lost",
        "name": "x2-lio",
        "state": "lost",
        "error": "lio is stale",
    }
    nav = SimpleNamespace(
        _world=SimpleNamespace(
            get_localization_hold=lambda: hold,
            stop=lambda: calls.__setitem__("stop", calls["stop"] + 1),
        ),
        _nav_loc_refine=True,
        _nav_loc_lost_fail_s=30.0,
        _note_base_stopped=lambda: None,
        _set_status=lambda **kw: status.update(kw),
    )
    ep = GoalEpisode(deadline=1000.0, last_replan=0.0, last_progress_at=0.0)
    pose = conv.Pose2D(0.0, 0.0, 0.0)
    r = lht.run_loc_hold_tick(nav, ep, pose=pose, dist_goal_m=5.0, tick_started=50.0)
    assert r.loc_hold_motion and not r.abort
    assert calls["stop"] == 1
    assert status["progress"]["localization_hold"]["pose_sensor"] == "x2-lio"
    clock["t"] += 31.0
    r = lht.run_loc_hold_tick(nav, ep, pose=pose, dist_goal_m=5.0, tick_started=81.0)
    assert r.abort
    assert status["state"] == "failed"
    assert "x2-lio" in status["error_msg"] and "lio is stale" in status["error_msg"]


def test_the_nav_hold_provider_reports_a_lost_pose_sensor(monkeypatch):
    import src.models.navigation as navigation

    svc = SimpleNamespace(
        pose_sensor_status=lambda: {"name": "x2-lio", "state": "lost", "error": "x"},
    )
    monkeypatch.setattr(navigation, "get_slam_service", lambda _name: svc)
    monkeypatch.setattr(navigation, "get_slam", lambda _name: None)
    got = navigation._localization_hold_provider("nav-slam")()  # noqa: SLF001
    assert got["status"] == "pose_sensor_lost" and got["name"] == "x2-lio"

    svc.pose_sensor_status = lambda: {"name": "x2-lio", "state": "ok"}
    assert navigation._localization_hold_provider("nav-slam")() is None  # noqa: SLF001
