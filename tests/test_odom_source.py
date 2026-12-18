import asyncio
import math

import pytest

pytest.importorskip("viam")
pytest.importorskip("viam.spatialmath")

from viam.components.movement_sensor import MovementSensor
from viam.proto.common import GeoPoint, Orientation, Vector3

from src.odom.source import (
    TypedMovementSensorOdom,
    TypedOdomConfig,
    read_typed_heading,
)


class FakeMovementSensor:
    """Minimal MovementSensor stand-in: typed getters + a call counter."""

    def __init__(
        self,
        *,
        angular_velocity=False,
        linear_acceleration=False,
        orientation=False,
        position=False,
        compass_heading=False,
        linear_velocity=False,
        av=(0.0, 0.0, 0.0),
        la=(0.0, 0.0, 0.0),
        lv=(0.0, 0.0, 0.0),
        orient=(0.0, 0.0, 1.0, 0.0),  # o_x, o_y, o_z, theta(deg): identity
        geo=(0.0, 0.0),  # (latitude, longitude)
        compass=0.0,
    ):
        self._props = MovementSensor.Properties(
            linear_acceleration_supported=linear_acceleration,
            angular_velocity_supported=angular_velocity,
            orientation_supported=orientation,
            position_supported=position,
            compass_heading_supported=compass_heading,
            linear_velocity_supported=linear_velocity,
        )
        self._av, self._la, self._lv = av, la, lv
        self._orient, self._geo, self._compass = orient, geo, compass
        self.calls = {}

    def _count(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1

    async def get_properties(self, **kw):
        self._count("get_properties")
        return self._props

    async def get_angular_velocity(self, **kw):
        self._count("get_angular_velocity")
        return Vector3(x=self._av[0], y=self._av[1], z=self._av[2])

    async def get_linear_acceleration(self, **kw):
        self._count("get_linear_acceleration")
        return Vector3(x=self._la[0], y=self._la[1], z=self._la[2])

    async def get_linear_velocity(self, **kw):
        self._count("get_linear_velocity")
        return Vector3(x=self._lv[0], y=self._lv[1], z=self._lv[2])

    async def get_orientation(self, **kw):
        self._count("get_orientation")
        return Orientation(
            o_x=self._orient[0],
            o_y=self._orient[1],
            o_z=self._orient[2],
            theta=self._orient[3],
        )

    async def get_position(self, **kw):
        self._count("get_position")
        return GeoPoint(latitude=self._geo[0], longitude=self._geo[1]), 0.0

    async def get_compass_heading(self, **kw):
        self._count("get_compass_heading")
        return self._compass

    async def get_readings(self, **kw):
        self._count("get_readings")
        # No euler block by default — forces GetOrientation path (OV).
        return {}


def _read(sensor, cfg=None):
    reader = TypedMovementSensorOdom(sensor, cfg)
    return asyncio.run(reader.read()), reader


def test_imu_path_yaw_and_accel_ignores_position():
    # mid360-like IMU: gyro + accel + orientation + position, no linear velocity.
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_acceleration=True,
        orientation=True,
        position=True,
        av=(0.0, 0.0, 30.0),  # 30 deg/s yaw
        la=(0.7, -0.2, 9.81),  # forward accel + gravity on z (level)
    )
    reading, _ = _read(s)
    assert reading.vtheta == pytest.approx(math.radians(30.0))
    assert reading.vx == 0.0 and reading.vy == 0.0
    # Level orientation -> gravity has no horizontal component; ax/ay pass through.
    assert reading.ax == pytest.approx(0.7)
    assert reading.ay == pytest.approx(-0.2)
    assert reading.pose is None  # Position ignored by default (tar pit)
    assert reading.heading_rad is None
    assert "get_position" not in s.calls  # never even queried


def test_wheel_path_uses_linear_velocity_and_skips_accel():
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        linear_acceleration=True,
        orientation=True,
        av=(0.0, 0.0, 10.0),
        lv=(0.5, 0.0, 0.0),
        la=(1.0, 1.0, 9.81),
    )
    # Explicit X-forward convention.
    reading, _ = _read(s, TypedOdomConfig(velocity_convention="x_forward"))
    assert reading.vx == pytest.approx(0.5)
    assert reading.vy == pytest.approx(0.0)
    assert reading.vtheta == pytest.approx(math.radians(10.0))
    # Velocity-only path dead-reckons an odom pose from twist.
    assert reading.pose is not None
    # Wheel twist present -> never double-integrate accel.
    assert reading.ax is None and reading.ay is None
    assert "get_linear_acceleration" not in s.calls


def test_viam_y_forward_keeps_forward_on_vy():
    """Agilex / wheeled: GetLinearVelocity.y is forward; keep it on odom vy."""
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        av=(0.0, 0.0, 0.0),
        lv=(0.0, 0.009, 0.0),  # proto-style: only y set
    )
    reading, reader = _read(s, TypedOdomConfig(velocity_convention="viam"))
    assert reading.vx == pytest.approx(0.0, abs=1e-12)
    assert reading.vy == pytest.approx(0.009)
    assert reading.vtheta == pytest.approx(0.0)
    assert reading.pose is not None  # twist integrator
    dbg = reader.debug_dict()
    assert dbg["raw_lv_y"] == pytest.approx(0.009)
    assert dbg["raw_lv_x"] == pytest.approx(0.0)
    assert dbg["remapped"] is False
    assert dbg["raw_av_z_deg_s"] == pytest.approx(0.0)
    assert dbg["velocity_convention"] == "viam"


def test_viam_twist_integrator_moves_forward_along_world_x():
    """Y-forward body vy integrates to +X in the world (theta=0)."""
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        av=(0.0, 0.0, 0.0),
        lv=(0.0, 0.5, 0.0),
    )
    times = iter([100.0, 100.2])
    reader = TypedMovementSensorOdom(
        s,
        TypedOdomConfig(velocity_convention="viam"),
        clock=lambda: next(times),
    )
    first = asyncio.run(reader.read())
    second = asyncio.run(reader.read())
    assert first.pose is not None and second.pose is not None
    assert first.pose.x == pytest.approx(0.0)
    assert second.pose.x == pytest.approx(0.1)  # 0.5 m/s * 0.2 s
    assert second.pose.y == pytest.approx(0.0, abs=1e-12)
    assert second.vy == pytest.approx(0.5)


def test_twist_integrator_holds_last_velocity_across_read_gap():
    """A read gap (busy module loop) must not drop travel.

    Robot drives 0.3 m/s; reads at t=0, 0.1, then nothing until t=2.6. The old
    dt clamp (0.5 s) credited 0.15 m for a 2.5 s gap — map pose fell ~0.6 m
    behind the robot (overshoot until manual refine). Zero-order hold credits
    the held velocity across the gap.
    """
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        av=(0.0, 0.0, 0.0),
        lv=(0.0, 0.3, 0.0),
    )
    times = iter([100.0, 100.1, 102.6])
    reader = TypedMovementSensorOdom(
        s,
        TypedOdomConfig(velocity_convention="viam"),
        clock=lambda: next(times),
    )
    asyncio.run(reader.read())
    asyncio.run(reader.read())
    third = asyncio.run(reader.read())
    assert third.pose is not None
    # 0.1 s + 2.5 s at 0.3 m/s = 0.78 m
    assert third.pose.x == pytest.approx(0.78, abs=1e-6)
    dbg = reader.debug_dict()
    assert dbg["gap_hold_events"] == 1
    assert dbg["last_sample_gap_s"] == pytest.approx(2.5)


def test_twist_integrator_caps_hold_on_very_long_gap():
    """Past MAX_HOLD_GAP_S the held velocity is no longer trusted."""
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        lv=(0.0, 0.3, 0.0),
    )
    times = iter([100.0, 100.1, 110.1])  # 10 s gap
    reader = TypedMovementSensorOdom(
        s,
        TypedOdomConfig(velocity_convention="viam"),
        clock=lambda: next(times),
    )
    asyncio.run(reader.read())
    asyncio.run(reader.read())
    third = asyncio.run(reader.read())
    # 0.1 s + capped 3.0 s at 0.3 m/s = 0.93 m (not 3.03 m)
    assert third.pose.x == pytest.approx(0.03 + 0.3 * reader.MAX_HOLD_GAP_S, abs=1e-6)


def test_twist_integrator_stopped_robot_gap_adds_nothing():
    """Held velocity of zero across a gap stays put."""
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        lv=(0.0, 0.0, 0.0),
    )
    times = iter([100.0, 100.1, 104.0])
    reader = TypedMovementSensorOdom(
        s,
        TypedOdomConfig(velocity_convention="viam"),
        clock=lambda: next(times),
    )
    for _ in range(2):
        asyncio.run(reader.read())
    third = asyncio.run(reader.read())
    assert third.pose.x == pytest.approx(0.0, abs=1e-12)
    assert third.pose.y == pytest.approx(0.0, abs=1e-12)


def test_empty_angular_vector3_is_valid_zero_rate():
    s = FakeMovementSensor(
        angular_velocity=True,
        linear_velocity=True,
        av=(0.0, 0.0, 0.0),
        lv=(0.0, 0.0, 0.0),
    )
    reading, reader = _read(s, TypedOdomConfig(velocity_convention="viam"))
    assert reading.vtheta == 0.0
    assert reader.debug_dict()["raw_av_z_deg_s"] == 0.0


def test_snap_heading_from_orientation():
    # Orientation = pure yaw 90 deg (identity axis +z, theta 90).
    s = FakeMovementSensor(
        angular_velocity=True,
        orientation=True,
        orient=(0.0, 0.0, 1.0, 90.0),
    )
    reading, _ = _read(s, TypedOdomConfig(snap_heading=True))
    assert reading.heading_rad == pytest.approx(math.pi / 2)


def test_trust_pose_reads_geo_overload():
    s = FakeMovementSensor(
        angular_velocity=True,
        orientation=True,
        position=True,
        geo=(2.0, 5.0),  # latitude=y=2, longitude=x=5
    )
    reading, _ = _read(s, TypedOdomConfig(trust_pose=True))
    assert reading.pose is not None
    assert reading.pose.x == pytest.approx(5.0)  # longitude -> x
    assert reading.pose.y == pytest.approx(2.0)  # latitude -> y


def test_properties_fetched_once():
    s = FakeMovementSensor(angular_velocity=True)
    reader = TypedMovementSensorOdom(s)
    asyncio.run(reader.read())
    asyncio.run(reader.read())
    assert s.calls["get_properties"] == 1


def test_empty_sensor_returns_zero_reading():
    s = FakeMovementSensor()  # advertises nothing
    reading, _ = _read(s)
    assert (reading.vx, reading.vy, reading.vtheta) == (0.0, 0.0, 0.0)
    assert reading.ax is None and reading.pose is None


def test_read_typed_heading_from_orientation():
    # OrientationVector: +z axis, theta -62.9 deg → yaw ≈ -62.9 deg.
    s = FakeMovementSensor(
        orientation=True,
        orient=(0.0, 0.0, 1.0, -62.9),
    )
    yaw, source, dbg = asyncio.run(read_typed_heading(s))
    assert source == "orientation"
    assert yaw == pytest.approx(math.radians(-62.9), abs=1e-3)
    assert "get_orientation" in s.calls
    assert dbg["orientation"]["ov_theta_deg"] == pytest.approx(-62.9, abs=1e-3)


def test_read_typed_heading_prefers_native_euler_like_wit_motion():
    """viam-modules/wit-motion exposes EulerAngles.Yaw; prefer readings.yaw."""

    class WitLike(FakeMovementSensor):
        async def get_readings(self, **kw):
            self._count("get_readings")
            return {
                "orientation": {
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": math.radians(90.0),
                }
            }

    s = WitLike(orientation=True, orient=(0.0, 0.0, 1.0, 22.5))  # OV deliberately wrong
    yaw, source, dbg = asyncio.run(read_typed_heading(s))
    assert source == "orientation_euler"
    assert yaw == pytest.approx(math.radians(90.0))
    assert dbg["native_yaw_deg"] == pytest.approx(90.0)
    # OV still captured for probe comparison.
    assert dbg["orientation"]["ov_theta_deg"] == pytest.approx(22.5)


def test_orientation_vector_yaw_is_the_heading_of_the_whole_rotation():
    from viam.proto.common import Orientation
    from viam.spatialmath import OrientationVector

    from src.geom import conversions as conv

    # Upright: theta is the heading.
    assert conv.orientation_vector_to_rpy(0.0, 0.0, 1.0, 90.0)[2] == pytest.approx(
        math.radians(90.0)
    )
    # Tilted: the heading of Rz(lon) Ry(lat) Rz(theta), as the SDK computes it,
    # about lon + theta, not theta. An AgiBot X2 leaning 7° toward 130° whose
    # lidar-inertial odometry faced 159°: its theta was 29°.
    _r, _p, y = conv.orientation_vector_to_rpy(-0.0852, 0.1017, 0.9912, 28.98)
    assert math.degrees(y) == pytest.approx(159.2, abs=0.2)
    for ox, oy, theta in ((0.02, -0.01, 90.0), (0.2, 0.1, -120.0), (-0.3, 0.05, 10.0)):
        oz = math.sqrt(1.0 - ox * ox - oy * oy)
        want = (
            OrientationVector.from_proto(
                Orientation(o_x=ox, o_y=oy, o_z=oz, theta=theta)
            )
            .to_quaternion()
            .to_euler_angles()
        )
        got = conv.orientation_vector_to_rpy(ox, oy, oz, theta)
        assert got == pytest.approx((want.roll, want.pitch, want.yaw), abs=1e-9)
    # The tilt itself is reported (about 1.3° for the first), not zeroed.
    r, p, _ = conv.orientation_vector_to_rpy(0.02, -0.01, 0.999, 90.0)
    tilt = math.acos(0.999 / math.sqrt(0.02**2 + 0.01**2 + 0.999**2))
    assert math.cos(r) * math.cos(p) == pytest.approx(math.cos(tilt))


def test_sync_heading_aligns_twist_integrator():
    s = FakeMovementSensor(linear_velocity=True, lv=(0.0, 0.5, 0.0))
    times = iter([10.0, 10.2])
    reader = TypedMovementSensorOdom(
        s,
        TypedOdomConfig(velocity_convention="viam"),
        clock=lambda: next(times),
    )
    asyncio.run(reader.read())
    reader.sync_heading(math.radians(90.0))
    second = asyncio.run(reader.read())
    # After sync to +90°, body +y forward integrates along world +Y.
    assert second.pose is not None
    assert second.pose.x == pytest.approx(0.0, abs=1e-9)
    assert second.pose.y == pytest.approx(0.1)


# -- a movement sensor whose axes differ from the base's -------------------------


def test_x_forward_leg_odometry_on_a_y_forward_base_reads_forward_on_vy():
    # AgiBot X2: leg odometry reports +x forward, +y left; the base drives on
    # Viam linear.y. Readings come out in the base's axes, so every consumer
    # that converts with base_velocity_convention gets forward right.
    s = FakeMovementSensor(
        angular_velocity=True, linear_velocity=True, lv=(0.5, 0.1, 0.0)
    )
    times = iter([100.0, 100.2])
    reader = TypedMovementSensorOdom(
        s,
        TypedOdomConfig(
            velocity_convention="viam", sensor_velocity_convention="x_forward"
        ),
        clock=lambda: next(times),
    )
    first = asyncio.run(reader.read())
    second = asyncio.run(reader.read())
    # Viam axes: +y forward, +x right; 0.1 m/s left is -0.1 on x.
    assert first.vy == pytest.approx(0.5)
    assert first.vx == pytest.approx(-0.1)
    # Dead reckoning: forward is world +X, left is world +Y.
    assert second.pose.x == pytest.approx(0.1)
    assert second.pose.y == pytest.approx(0.02)
    dbg = reader.debug_dict()
    assert dbg["remapped"] is True
    assert (dbg["raw_lv_x"], dbg["raw_lv_y"]) == (
        pytest.approx(0.5),
        pytest.approx(0.1),
    )


@pytest.mark.parametrize(
    "base, sensor, lv, expected",
    [
        ("viam", "", (0.1, 0.5), (0.1, 0.5)),
        ("viam", "viam", (0.1, 0.5), (0.1, 0.5)),
        ("viam", "mir", (0.1, 0.5), (0.1, 0.5)),
        ("x_forward", "x_forward", (0.5, 0.1), (0.5, 0.1)),
        # A Y-forward sensor on an X-forward base: forward 0.5, right 0.1.
        ("x_forward", "viam", (0.1, 0.5), (0.5, -0.1)),
    ],
)
def test_sensor_axes_convert_only_when_they_differ(base, sensor, lv, expected):
    s = FakeMovementSensor(linear_velocity=True, lv=(*lv, 0.0))
    reading, reader = _read(
        s,
        TypedOdomConfig(velocity_convention=base, sensor_velocity_convention=sensor),
    )
    assert (reading.vx, reading.vy) == (
        pytest.approx(expected[0]),
        pytest.approx(expected[1]),
    )
    assert reader.debug_dict()["remapped"] is (lv != expected)


def test_wheel_odometry_reads_the_lean_only_once_asked():
    # Wheel/leg odometry needs no orientation for its twist, so the reader
    # skips it; leveling 3D clouds needs the lean.
    s = FakeMovementSensor(
        angular_velocity=True, linear_velocity=True, orientation=True
    )
    reader = TypedMovementSensorOdom(s, TypedOdomConfig())
    plain = asyncio.run(reader.read())
    assert plain.roll is None and plain.pitch is None
    assert "get_orientation" not in s.calls
    reader.want_lean()
    leaning = asyncio.run(reader.read())
    assert leaning.roll == pytest.approx(0.0) and leaning.pitch == pytest.approx(0.0)
    assert s.calls["get_orientation"] == 1
    # Without orientation support, asking changes nothing.
    bare = FakeMovementSensor(angular_velocity=True, linear_velocity=True)
    bare_reader = TypedMovementSensorOdom(bare, TypedOdomConfig(read_lean=True))
    assert asyncio.run(bare_reader.read()).pitch is None
    assert "get_orientation" not in bare.calls


def test_a_leaning_robots_orientation_keeps_its_roll_and_pitch():
    # A live AgiBot X2 standing still (2026-12-14): its torso IMU's
    # GetOrientation, and its accelerometer, which reads gravity as 4.97° of
    # nose-down pitch and 0.64° of roll. Near-level orientations once came
    # back with roll and pitch zeroed, so nothing was leveled.
    from src.geom import conversions as conv

    ov = (0.02166865622027858, -0.08389315462374247, 0.9962391315634969, 7.26615944)
    roll, pitch, yaw = conv.euler_from_orientation_vector(*ov)
    assert math.degrees(pitch) == pytest.approx(4.93, abs=0.01)
    assert math.degrees(roll) == pytest.approx(0.63, abs=0.01)
    # The heading of the whole rotation, about lon (-75.5°) + theta (7.27°), as the SDK has it.
    assert math.degrees(yaw) == pytest.approx(-68.22, abs=0.01)
    ax, ay = conv.gravity_compensated_body_accel(
        (-0.8495443336661904, 0.10989720258899033, 9.779705294451118), roll, pitch, yaw
    )
    assert abs(ax) < 0.02 and abs(ay) < 0.02  # gravity gone, robot still


def test_near_level_roll_and_pitch_match_viams_own_conversion():
    from viam.spatialmath import OrientationVector

    from src.geom import conversions as conv

    rng = __import__("numpy").random.default_rng(3)
    for _ in range(200):
        tilt = math.radians(rng.uniform(0.0, 19.0))
        lon = rng.uniform(-math.pi, math.pi)
        theta = rng.uniform(-180.0, 180.0)
        o = (
            math.sin(tilt) * math.cos(lon),
            math.sin(tilt) * math.sin(lon),
            math.cos(tilt),
        )
        roll, pitch, _yaw = conv.euler_from_orientation_vector(*o, theta)
        e = (
            OrientationVector.from_proto(
                Orientation(o_x=o[0], o_y=o[1], o_z=o[2], theta=theta)
            )
            .to_quaternion()
            .to_euler_angles()
        )
        assert roll == pytest.approx(e.roll, abs=1e-9)
        assert pitch == pytest.approx(e.pitch, abs=1e-9)


def test_an_upside_down_sensor_still_reports_no_tilt():
    from src.geom import conversions as conv

    roll, pitch, yaw = conv.euler_from_orientation_vector(0.05, 0.0, -0.998, 30.0)
    assert (roll, pitch) == (0.0, 0.0)
    assert math.degrees(yaw) == pytest.approx(-30.0)


def test_slam_takes_the_movement_sensors_own_pose_when_asked():
    # movement_sensor_pose: for a sensor that is odometry already (lidar-inertial
    # odometry), SLAM reads its pose instead of adding up its velocities.
    from src.config import SlamConfig
    from src.models.slam import SlamService

    base = {"base": "b", "lidar": "l", "movement_sensor": "lio"}
    assert SlamConfig.from_dict(base).movement_sensor_pose is False
    for want in (False, True):
        svc = SlamService.__new__(SlamService)
        svc._movement_sensor = object()  # noqa: SLF001
        svc._cfg = SlamConfig.from_dict({**base, "movement_sensor_pose": want})  # noqa: SLF001
        reader = svc._make_typed_odom_reader()  # noqa: SLF001
        assert reader._cfg.trust_pose is want  # noqa: SLF001
