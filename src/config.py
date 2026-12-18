"""Typed configuration objects parsed from Viam component attributes.

Keeping these as plain dataclasses (no Viam SDK imports) makes the parsing
logic easy to unit-test and shareable between the models and the runtime layer.
"""

from __future__ import annotations

import math
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# How the base can move, as nav uses it:
# - ``differential``: forward/back and turn (``vy`` is always 0).
# - ``crab``: that, or forward/back and sideways, but never sideways while
#   turning: four-wheel steering with Ackermann and crab modes (AgiBot G2).
# - ``omni``: any mix of forward, sideways and turn (mecanum, omni wheels, swerve).
# - ``ackermann``: a car-like base that turns only while it drives, no tighter
#   than ``min_turning_radius_m``; it never turns in place or slides.
DIFFERENTIAL = "differential"
CRAB = "crab"
OMNI = "omni"
ACKERMANN = "ackermann"
KINEMATICS = {DIFFERENTIAL, CRAB, OMNI, ACKERMANN}
# Kinematics that can move sideways.
SIDEWAYS_KINEMATICS = {CRAB, OMNI}

MODE_MAPPING = "mapping"
MODE_LOCALIZING = "localizing"
SLAM_MODES = {MODE_MAPPING, MODE_LOCALIZING}

BASE_VELOCITY_VIAM = "viam"
# Body frame with +X forward, +Y left.
BASE_VELOCITY_X_FORWARD = "x_forward"
# Legacy alias accepted in config.
BASE_VELOCITY_MIR = "mir"  # alias of viam (Y-forward)
BASE_VELOCITY_CONVENTIONS = {
    BASE_VELOCITY_VIAM,
    BASE_VELOCITY_X_FORWARD,
    BASE_VELOCITY_MIR,
}
# Conventions that put body forward (vx) on Viam ``linear.y``.
BASE_VELOCITY_Y_FORWARD = {BASE_VELOCITY_VIAM, BASE_VELOCITY_MIR}

LIDAR_SCAN_AUTO = "auto"
LIDAR_SCAN_GET_LASER_SCAN = "get_laser_scan"
LIDAR_SCAN_POINT_CLOUD = "point_cloud"
LIDAR_SCAN_SOURCES = {
    LIDAR_SCAN_AUTO,
    LIDAR_SCAN_GET_LASER_SCAN,
    LIDAR_SCAN_POINT_CLOUD,
}

# Point-cloud axis convention *before* the mount transform.
# ``sensor``: X forward, Y left, Z up (RPLIDAR / Livox body).
# ``camera_optical``: X right, Y down, Z forward (RealSense / OpenCV optical).
CLOUD_FRAME_SENSOR = "sensor"
CLOUD_FRAME_CAMERA_OPTICAL = "camera_optical"
CLOUD_FRAMES = {CLOUD_FRAME_SENSOR, CLOUD_FRAME_CAMERA_OPTICAL}


PLANE_ODOMETRY_MODES = ("auto", "on", "off")


def _plane_odometry_mode(value) -> str:
    """``plane_odometry`` as one of ``PLANE_ODOMETRY_MODES`` (true/false read as on/off)."""
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value).strip().lower()
    if mode not in PLANE_ODOMETRY_MODES:
        raise ValueError(f"plane_odometry must be one of {list(PLANE_ODOMETRY_MODES)}")
    return mode


def _lean_sensor_mount(value) -> Optional[Tuple[float, float, float]]:
    """``lean_sensor_mount`` ``{"theta", "pitch", "roll"}`` (radians) as a tuple, or None."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(
            'lean_sensor_mount must be an object such as {"theta": 0, "pitch": 0, "roll": 0}'
        )
    return (
        float(value.get("theta", 0.0)),
        float(value.get("pitch", 0.0)),
        float(value.get("roll", 0.0)),
    )


def _heading_recover_max_deg(value) -> float:
    """``heading_recover_max_deg`` in [0, 180]; 180 searches the whole circle, 0 is off."""
    deg = float(value)
    if not 0.0 <= deg <= 180.0:
        raise ValueError("heading_recover_max_deg must be from 0 to 180")
    return deg


def _record_dir(value) -> Optional[str]:
    """``record_dir``: a folder path, or None (empty means none)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("record_dir must be a folder path")
    return value.strip() or None


def _record_gb(name: str, value, *, above_zero: bool = False) -> float:
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or (above_zero and out == 0.0):
        raise ValueError(f"{name} must be {'above' if above_zero else 'at least'} 0")
    return out


def default_lidar_shm_name(component_name: str) -> str:
    """Match ``viam-labs:nav-stack:rplidar`` default writer name."""
    import re

    slug = re.sub(r"[^A-Za-z0-9_-]+", "", str(component_name)) or "lidar"
    return f"/viam-pc-{slug}"


def default_imu_shm_name(component_name: str) -> str:
    """Match ``viam-labs:nav-stack:wit-imu`` default writer name."""
    import re

    slug = re.sub(r"[^A-Za-z0-9_-]+", "", str(component_name)) or "imu"
    return f"/viam-imu-{slug}"


IMU_ODOM_COAST = "coast"
IMU_ODOM_ACCEL_ONLY = "accel_only"
IMU_ODOM_NONE = "none"
IMU_ODOM_MODES = {IMU_ODOM_COAST, IMU_ODOM_ACCEL_ONLY, IMU_ODOM_NONE}


def body_linear_to_viam_mm_s(
    vx_mps: float,
    vy_mps: float,
    convention: str = BASE_VELOCITY_VIAM,
) -> tuple[float, float]:
    """Convert body-frame linear speeds (m/s) to Viam base ``SetVelocity`` mm/s.

    The body frame is +x forward, +y left.

    Default ``viam`` convention (also ``mir``): Viam ``linear.y`` is forward and
    ``linear.x`` is to the right. Body forward (``vx``) goes on ``linear.y``;
    body left (``vy``) goes on ``linear.x`` with its sign turned, the inverse
    of ``sensor_twist_to_body``. ``rdk:builtin:wheeled`` and MiR bases only
    drive on Y; a base that moves sideways (an AgiBot G2) reads ``linear.x``.

    ``x_forward``: Viam ``linear.x`` = body forward, ``linear.y`` = body left —
    for bases that consume X as forward.
    """
    if convention in BASE_VELOCITY_Y_FORWARD:
        # "+ 0.0" keeps a zero sideways speed from going out as -0.0.
        return -vy_mps * 1000.0 + 0.0, vx_mps * 1000.0
    return vx_mps * 1000.0, vy_mps * 1000.0


def body_vtheta_to_viam_angular_deg_s(vtheta_rad_s: float) -> float:
    """Convert body angular rate (rad/s) to Viam ``Base.SetVelocity`` deg/s.

    Viam's protobuf / Python SDK document ``angular.z`` as degrees per second.
    Controllers and builtin nav keep rad/s internally
    (``max_vel_theta``, ``min_cmd_vel_theta``, ``cmd_vtheta_rad_s``); convert
    only at the SetVelocity call site — never change those config/status units.
    """
    import math

    return math.degrees(float(vtheta_rad_s))


def body_twist_to_viam_set_velocity(
    vx_mps: float,
    vy_mps: float,
    vtheta_rad_s: float,
    convention: str = BASE_VELOCITY_VIAM,
) -> tuple[float, float, float]:
    """Body twist → Viam SetVelocity ``(linear.x_mm_s, linear.y_mm_s, angular.z_deg_s)``."""
    lx, ly = body_linear_to_viam_mm_s(vx_mps, vy_mps, convention)
    return lx, ly, body_vtheta_to_viam_angular_deg_s(vtheta_rad_s)


def sensor_twist_to_body(
    vx: float,
    vy: float,
    convention: str = BASE_VELOCITY_VIAM,
) -> tuple[float, float]:
    """Map sensor-native body linear twist to nav body (x forward, y left).

    ``viam`` / ``mir``: sensor +y is forward, +x is right → body ``(vy, -vx)``.
    ``x_forward``: already X-forward / Y-left — pass through.
    """
    if convention in BASE_VELOCITY_Y_FORWARD:
        return float(vy), -float(vx)
    return float(vx), float(vy)


def twist_between_conventions(
    vx: float, vy: float, source: str, target: str
) -> tuple[float, float]:
    """Re-express a linear twist given in ``source`` axes in ``target`` axes.

    For a movement sensor whose axes differ from the base's: an AgiBot X2's leg
    odometry reports +x forward while its base drives on Viam ``linear.y``.
    """
    fwd, left = sensor_twist_to_body(vx, vy, source)
    if target in BASE_VELOCITY_Y_FORWARD:
        # +y forward, +x right.
        return -left + 0.0, fwd
    return fwd, left


def viam_set_velocity_to_body_twist(
    linear_x_mm_s: float,
    linear_y_mm_s: float,
    angular_z_deg_s: float,
    convention: str = BASE_VELOCITY_VIAM,
) -> tuple[float, float, float]:
    """Inverse of ``body_twist_to_viam_set_velocity`` (mm/s + deg/s → body m/s + rad/s)."""
    import math

    lx = float(linear_x_mm_s) / 1000.0
    ly = float(linear_y_mm_s) / 1000.0
    if convention in BASE_VELOCITY_Y_FORWARD:
        # Forward is on Viam linear.y; linear.x is to the right, body +y is left.
        vx_mps, vy_mps = ly, -lx + 0.0
    else:
        vx_mps, vy_mps = lx, ly
    return vx_mps, vy_mps, math.radians(float(angular_z_deg_s))


@dataclass
class SimConfig:
    """Builtin simulation (raycast world + ``sim-base``), nested under slam ``sim``."""

    enabled: bool = False
    # Shared registry key so ``sim-base`` and SLAM ``SimSensors`` find one world.
    world_name: str = "default"
    # Optional ``.npy`` (+ sibling ``.json`` meta). Empty → built-in L-corridor.
    map_path: Optional[str] = None
    # Built-in preset name ("corridor", "apartment"). Takes precedence over
    # ``map_path`` when set; empty falls through to ``map_path`` or the default.
    map_preset: Optional[str] = None
    seed_x: float = 1.0
    seed_y: float = 1.0
    seed_theta: float = 0.0
    scan_bins: int = 360
    range_min: float = 0.05
    range_max: float = 20.0
    # Velocity convention for decoding Base.SetVelocity into SimWorld (match slam).
    base_velocity_convention: str = BASE_VELOCITY_VIAM

    @classmethod
    def from_dict(cls, d: Mapping) -> "SimConfig":
        if not d:
            return cls()
        convention = d.get("base_velocity_convention", BASE_VELOCITY_VIAM)
        if convention not in BASE_VELOCITY_CONVENTIONS:
            raise ValueError(
                f"sim.base_velocity_convention must be one of "
                f"{sorted(BASE_VELOCITY_CONVENTIONS)}"
            )
        if convention == BASE_VELOCITY_MIR:
            convention = BASE_VELOCITY_VIAM
        map_path = d.get("map_path")
        map_preset = d.get("map_preset")
        overrides: Dict[str, Any] = {
            "base_velocity_convention": str(convention),
            "map_path": str(map_path).strip() or None if map_path else None,
            "map_preset": str(map_preset).strip() or None if map_preset else None,
        }
        if "world_name" in d:
            overrides["world_name"] = str(d.get("world_name") or "default")
        return _dataclass_from_dict(cls, d, overrides=overrides)


@dataclass
class LidarConfig:
    """A single lidar and its mount transform (base_link -> laser_N)."""

    name: str
    x: float = 0.0  # meters, in base_link
    y: float = 0.0
    z: float = 0.0
    theta: float = 0.0  # radians, yaw in base_link
    # Mount tilt (radians). Positive pitch = sensor forward axis tilted down.
    # Levels the cloud before z filtering; a ~2 deg mast tilt is enough to pull
    # floor returns into the z band at 15-20 m (phantom borders at max range).
    pitch: float = 0.0
    roll: float = 0.0
    min_range: float = 0.05  # meters
    max_range: float = 25.0  # meters
    # Height band for 3D lidars / depth cameras when ``get_point_cloud`` returns
    # points in ``base_link`` (Z = height above the floor). Keeps floor/ceiling
    # out of the 2D scan fed to builtin SLAM.
    z_min: float = -0.2
    z_max: float = 2.0
    # How to read this lidar: ``auto`` tries mir-base-style ``get_laser_scan``
    # then falls back to ``get_point_cloud``; use ``point_cloud`` for Livox /
    # depth cameras that only expose ``NextPointCloud``.
    scan_source: str = LIDAR_SCAN_AUTO
    # Set true when ``get_point_cloud`` already returns ``base_link`` points
    # (skip the mount transform — avoids double-offset on some Livox setups).
    points_in_base_link: bool = False
    # Optional POSIX shm object (e.g. ``/viam-pc-lidar``) in the
    # viam-shared-memory-test double-buffer layout. When set, scan paths
    # (bridge + builtin ViamWorldIO) try shm before ``get_point_cloud``.
    # Omitted → default ``/viam-pc-<name>`` (matches nav-stack rplidar). Set
    # ``shm_name: ""`` to disable shm and force gRPC.
    shm_name: Optional[str] = None
    shm_region_size: int = 2 * 1024 * 1024
    # If true, never fall back to gRPC GetPointCloud when shm is empty/missing.
    shm_required: bool = False
    # When true, this sensor feeds nav obstacle avoidance / local costmap only —
    # it is excluded from SLAM scan-matching and map updates. Use for a short-
    # range depth camera alongside a real lidar.
    obstacles_only: bool = False
    # Axis convention of ``get_point_cloud`` *before* mount. RealSense / OpenCV
    # depth clouds are ``camera_optical`` (Z forward); treating them as
    # ``sensor`` (X forward) collapses depth into height and paints a blob on
    # the robot in the local costmap.
    cloud_frame: str = CLOUD_FRAME_SENSOR
    # Horizontal field of view of an ``obstacles_only`` sensor (degrees,
    # centred on its forward axis; RealSense D4xx depth is ~87). Obstacles it
    # saw are remembered once they leave this view until it looks again.
    fov_deg: float = 87.0
    # Vertical field of view (degrees). Overhead returns leave this view as the
    # cart approaches; RealSense D4xx depth is ~58.
    vfov_deg: float = 58.0
    # Drop returns whose base_link XY is inside the robot body: the box when
    # known, else a ``robot_radius`` disc (0 = unknown, no crop). Stamped by
    # ``stamp_lidar_footprint`` from config and the base framesystem.
    crop_inside_footprint: bool = True
    footprint_length_m: float = 0.0
    footprint_width_m: float = 0.0
    footprint_radius_m: float = 0.0
    # Set at runtime, not from config: which base_link (N, 3) points are the
    # robot seeing its own arms, grippers and attachments, posed from their
    # joints (``robot_body``). Only with ``crop_inside_footprint``.
    self_filter: Optional[Any] = field(default=None, repr=False, compare=False)
    # Ask the driver for only the points kept here (``extra.crop`` on
    # GetPointCloud; see ``driver_crop``). A driver that does not know it
    # ignores it; one that rejects it is asked without it from then on.
    crop_in_driver: bool = True

    def driver_crop(self) -> Optional[dict]:
        """``extra`` for GetPointCloud asking for this lidar's band, range and the points off the robot.

        Judged with this mount, the way ``prepare_lidar_point_cloud`` judges
        them; the driver sends the points it keeps unchanged, in its own
        frame. The cloud is still cropped here too. On G2-Genie's Livox
        lidars about half of each 20,000-point scan is floor, ceiling or the
        robot itself, and every SLAM tick read two of them over gRPC.
        """
        if not self.crop_in_driver or self.cloud_frame != CLOUD_FRAME_SENSOR:
            return None
        crop: dict = {
            "z_min": float(self.z_min),
            "z_max": float(self.z_max),
            "min_range": max(0.0, float(self.min_range)),
        }
        if self.max_range > 0:
            crop["max_range"] = float(self.max_range)
        if not self.points_in_base_link:
            crop["mount"] = {
                "x": float(self.x),
                "y": float(self.y),
                "z": float(self.z),
                "roll": float(self.roll),
                "pitch": float(self.pitch),
                "theta": float(self.theta),
            }
        if self.crop_inside_footprint:
            if self.footprint_length_m > 0 and self.footprint_width_m > 0:
                crop["footprint"] = {
                    "length": float(self.footprint_length_m),
                    "width": float(self.footprint_width_m),
                }
            elif self.footprint_radius_m > 0:
                crop["footprint"] = {"radius": float(self.footprint_radius_m)}
        return {"crop": crop}

    @classmethod
    def from_dict(cls, d: Mapping) -> "LidarConfig":
        if isinstance(d, str):
            name = d
            return cls(name=name, shm_name=default_lidar_shm_name(name))
        mount = d.get("mount", {}) or {}
        scan_source = str(d.get("scan_source", LIDAR_SCAN_AUTO))
        if scan_source not in LIDAR_SCAN_SOURCES:
            raise ValueError(
                f"lidar scan_source must be one of {sorted(LIDAR_SCAN_SOURCES)}"
            )
        cloud_frame = str(d.get("cloud_frame", CLOUD_FRAME_SENSOR)).strip().lower()
        if cloud_frame not in CLOUD_FRAMES:
            raise ValueError(f"lidar cloud_frame must be one of {sorted(CLOUD_FRAMES)}")
        name = d["name"]
        if "shm_name" in d:
            raw = d.get("shm_name")
            shm_name_s = str(raw).strip() if raw else ""
            shm_name = shm_name_s or None
        else:
            shm_name = default_lidar_shm_name(str(name))
        region = int(
            d.get("shm_region_size", d.get("shm_region_size_bytes", 2 * 1024 * 1024))
        )
        if region <= 0 or region % 2 != 0:
            raise ValueError("lidar shm_region_size must be a positive even byte count")
        return cls(
            name=name,
            x=float(mount.get("x", d.get("x", 0.0))),
            y=float(mount.get("y", d.get("y", 0.0))),
            z=float(mount.get("z", d.get("z", 0.0))),
            theta=float(mount.get("theta", d.get("theta", 0.0))),
            pitch=float(mount.get("pitch", d.get("pitch", 0.0))),
            roll=float(mount.get("roll", d.get("roll", 0.0))),
            min_range=float(d.get("min_range", 0.05)),
            max_range=float(d.get("max_range", 25.0)),
            z_min=float(d.get("z_min", -0.2)),
            z_max=float(d.get("z_max", 2.0)),
            scan_source=scan_source,
            points_in_base_link=bool(d.get("points_in_base_link", False)),
            shm_name=shm_name,
            shm_region_size=region,
            shm_required=bool(d.get("shm_required", False)),
            obstacles_only=bool(d.get("obstacles_only", False)),
            cloud_frame=cloud_frame,
            fov_deg=float(d.get("fov_deg", 87.0)),
            vfov_deg=float(d.get("vfov_deg", 58.0)),
            crop_inside_footprint=bool(d.get("crop_inside_footprint", True)),
            crop_in_driver=bool(d.get("crop_in_driver", True)),
        )


@dataclass
class MapSettings:
    """Map / scan settings used by builtin SLAM (resolution, range, travel gates).

    Config attribute is ``map``. Common knobs ``resolution`` and
    ``max_laser_range`` may also be set at the SLAM service top level.
    """

    resolution: float = 0.05  # meters/cell
    minimum_travel_distance: float = 0.3  # meters before adding a new scan
    minimum_travel_heading: float = 0.3  # radians before adding a new scan
    max_laser_range: float = 25.0  # meters

    @classmethod
    def from_dict(cls, d: Mapping) -> "MapSettings":
        if not d:
            return cls()
        return _dataclass_from_dict(cls, d)


NAV_BACKEND_BUILTIN = "builtin"
NAV_BACKENDS = frozenset({NAV_BACKEND_BUILTIN})

SLAM_BACKEND_BUILTIN = "builtin"
SLAM_BACKENDS = frozenset({SLAM_BACKEND_BUILTIN})

# Common nav tuning accepted at the service top level (also under ``builtin``).
_TOP_LEVEL_NAV_TUNING_KEYS = ("xy_goal_tolerance", "yaw_goal_tolerance")


def _positive_hz(value, name: str) -> float:
    hz = float(value)
    if hz <= 0.0:
        raise ValueError(f"{name} must be > 0, got {hz}")
    return hz


def _optional_positive(value) -> Optional[float]:
    """Parse an optional positive dimension; absent / non-positive -> None."""
    if value is None:
        return None
    parsed = float(value)
    return parsed if parsed > 0.0 else None


def _safety_arc_overrides(d: Mapping) -> Dict[str, Any]:
    """Parse the ``safety_arc_*`` attributes; a bad one is refused, never ignored.

    A limit that quietly fell back to "off" would let the robot reverse at
    full speed with nobody the wiser.
    """
    out: Dict[str, Any] = {}
    ranges = {
        "safety_arc_deg": (0.0, 360.0, "0 to 360 degrees"),
        "safety_arc_center_deg": (-180.0, 180.0, "-180 to 180 degrees"),
        "safety_arc_outside_max_velocity": (0.0, math.inf, ">= 0 m/s"),
    }
    for key, (low, high, wanted) in ranges.items():
        raw = d.get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = math.nan
        if (
            isinstance(raw, bool)
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be {wanted}, got {raw!r}")
        out[key] = value
    return out


@dataclass(frozen=True)
class Footprint:
    """Robot body on the floor (metres, +X forward). Unknown sides are ``None``."""

    length_m: Optional[float] = None
    width_m: Optional[float] = None
    radius_m: Optional[float] = None
    source: str = "none"

    @property
    def is_box(self) -> bool:
        return bool(self.length_m and self.width_m)


def resolve_footprint(
    d: Mapping, box: Optional[Tuple[float, float]] = None
) -> Footprint:
    """Config ``footprint_length_m`` / ``footprint_width_m`` win per side.

    ``box`` is the framesystem base box as ``(forward, lateral)`` metres and
    fills whichever side config left unset. A side still unknown while the
    other is known takes ``2 * robot_radius``. Absent, ``0`` and ``null`` all
    mean "not set".
    """
    length = _optional_positive(d.get("footprint_length_m"))
    width = _optional_positive(d.get("footprint_width_m"))
    radius = _optional_positive(d.get("robot_radius"))
    src_l = "config" if length else ""
    src_w = "config" if width else ""
    if box is not None:
        if length is None:
            length, src_l = float(box[0]), "framesystem"
        if width is None:
            width, src_w = float(box[1]), "framesystem"
    if radius is not None and (length is None) != (width is None):
        if length is None:
            length, src_l = 2.0 * radius, "robot_radius"
        else:
            width, src_w = 2.0 * radius, "robot_radius"
    if length and width:
        source = src_l if src_l == src_w else f"length={src_l} width={src_w}"
    elif radius is not None:
        source = "robot_radius"
    else:
        source = "none"
    return Footprint(length_m=length, width_m=width, radius_m=radius, source=source)


def footprint_robot_radius(fp: Footprint, default: float) -> float:
    """Nav ``robot_radius``: config, else the box's half-width, else ``default``."""
    if fp.radius_m is not None:
        return float(fp.radius_m)
    if fp.is_box:
        return min(float(fp.length_m), float(fp.width_m)) / 2.0
    return float(default)


def stamp_lidar_footprint(lidars: Sequence["LidarConfig"], fp: Footprint) -> None:
    """Crop each lidar to the body box, else a ``robot_radius`` disc, else nothing."""
    for lidar in lidars:
        if not lidar.crop_inside_footprint:
            continue
        if fp.is_box:
            lidar.footprint_length_m = float(fp.length_m)
            lidar.footprint_width_m = float(fp.width_m)
            lidar.footprint_radius_m = 0.0
        else:
            lidar.footprint_length_m = 0.0
            lidar.footprint_width_m = 0.0
            lidar.footprint_radius_m = float(fp.radius_m or 0.0)


def _config_field_defaults(cls) -> Dict[str, Any]:
    """Field name → default value (evaluates ``default_factory`` when needed)."""
    out: Dict[str, Any] = {}
    for f in fields(cls):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:  # type: ignore[misc]
            out[f.name] = f.default_factory()  # type: ignore[misc]
    return out


def _coerce_config_value(default: Any, raw: Any) -> Any:
    """Cast ``raw`` to the type implied by the dataclass field default."""
    if isinstance(default, bool):
        return bool(raw)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, str):
        return default if raw is None else str(raw)
    if isinstance(default, Mapping):
        return dict(raw) if raw else dict(default)
    if isinstance(default, list):
        return list(raw) if raw is not None else list(default)
    return raw


def _dataclass_from_dict(
    cls,
    d: Mapping,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
):
    """Build ``cls`` from ``d``; missing keys keep dataclass field defaults.

    ``overrides`` supplies values that need custom parsing (normalization,
    validators, or context-dependent defaults). Keys present only in ``d`` are
    coerced from the field default's type.
    """
    overrides = dict(overrides or {})
    defs = _config_field_defaults(cls)
    kwargs: Dict[str, Any] = dict(overrides)
    for name, default in defs.items():
        if name in kwargs:
            continue
        if name not in d:
            continue
        kwargs[name] = _coerce_config_value(default, d[name])
    return cls(**kwargs)


def _merge_top_level_nav_tuning(d: Mapping) -> dict:
    """Build the ``builtin`` attribute dict: nested block wins over top-level."""
    merged = {key: d[key] for key in _TOP_LEVEL_NAV_TUNING_KEYS if key in d}
    nested = d.get("builtin") or {}
    merged.update(dict(nested))
    return merged


BUILTIN_PLANNER_ASTAR = "astar"
BUILTIN_PLANNER_LAZY_THETA = "lazy_theta_star"
BUILTIN_PLANNERS = frozenset({BUILTIN_PLANNER_ASTAR, BUILTIN_PLANNER_LAZY_THETA})


def normalize_builtin_planner(name: Optional[str]) -> str:
    """Map config aliases onto ``astar`` / ``lazy_theta_star``."""
    if not name:
        return BUILTIN_PLANNER_LAZY_THETA
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "astar": BUILTIN_PLANNER_ASTAR,
        "a_star": BUILTIN_PLANNER_ASTAR,
        "gridbased": BUILTIN_PLANNER_ASTAR,
        "builtinastar": BUILTIN_PLANNER_ASTAR,
        "lazy_theta_star": BUILTIN_PLANNER_LAZY_THETA,
        "lazy_theta*": BUILTIN_PLANNER_LAZY_THETA,
        "lazythetastar": BUILTIN_PLANNER_LAZY_THETA,
        "theta_star": BUILTIN_PLANNER_LAZY_THETA,
        "thetastar": BUILTIN_PLANNER_LAZY_THETA,
    }
    if key in aliases:
        return aliases[key]
    if key in BUILTIN_PLANNERS:
        return key
    raise ValueError(
        f"builtin.planner must be one of {sorted(BUILTIN_PLANNERS)} "
        f"(aliases: LazyThetaStar, AStar); got {name!r}"
    )


@dataclass
class BuiltinNavConfig:
    """Tuning for the in-module navigator.

    Footprint / velocity limits stay top-level on ``NavConfig``. Defaults are
    tuned for builtin SLAM + pure pursuit.

    Config attribute is ``builtin``. Common knobs ``xy_goal_tolerance`` and
    ``yaw_goal_tolerance`` may also be set at the navigation service top
    level.
    """

    # ``lazy_theta_star`` (default) or ``astar``.
    planner: str = BUILTIN_PLANNER_LAZY_THETA
    # Regulated pure pursuit lookahead: velocity-scaled and clamped to
    # [min, max]; ``lookahead_m`` is the fallback when starting from rest.
    # Longer = smoother / less sensitive to SLAM pose jitter but cuts corners
    # more; shorter = tighter tracking. Soft-loc holds + pose noise still
    # hunt below ~1.1 m on skid-steer, so defaults sit a bit longer.
    lookahead_m: float = 1.35
    min_lookahead_m: float = 1.1
    max_lookahead_m: float = 1.55
    replan_period_s: float = 1.0
    # Minimum per-goal timeout. Long routes get 3x their full-speed drive
    # time instead; time stopped for localization is not counted.
    timeout_s: float = 300.0
    # Base.SetVelocity wait on the shared module event loop. Mapping+SLAM can
    # briefly starve the loop; 2s was aborting goals on capable hardware.
    drive_timeout_s: float = 5.0
    # Consecutive SetVelocity timeouts before aborting the goal.
    drive_timeout_streak: int = 20
    cost_scaling_factor: float = 4.0
    # Extra planning clearance past hard+soft inflation (not drawn as soft).
    clearance_preference_m: float = 0.50
    xy_goal_tolerance: float = 0.25  # meters
    yaw_goal_tolerance: float = 0.35  # radians (~20 deg; mugger uses 0.6)
    # After XY is inside tolerance, accept the goal if the final spin stops
    # reducing heading error for this long. A spin that is still closing the
    # gap is not cut off. 0 disables the give-up.
    yaw_align_timeout_s: float = 12.0
    # Reject plans whose free-cell goal snap exceeds this (metres). Live scan
    # inflation used to snap the goal ~1 m away and then "succeed" there.
    max_goal_snap_m: float = 0.5
    # Final approach: cap linear speed within this distance of the goal.
    approach_dist_m: float = 0.35
    # Stop and turn in place when the path ahead bears more than
    # ``rotate_in_place_rad`` off the heading, and keep turning until it is
    # under ``rotate_exit_rad``. Between the two the robot drives an arc. The
    # defaults suit a base that can hold an arc. Lower both (say 0.26 and
    # 0.09) for a base that turns slowly or tracks arcs badly, so it turns,
    # drives straight and turns again.
    rotate_in_place_rad: float = math.radians(60.0)
    rotate_exit_rad: float = math.radians(25.0)
    # Post-process global plans (shortcut + resample) before following.
    # Coarser densify: cell-scale jogs feed pure-pursuit κ flicker on straights.
    smooth_path: bool = True
    smooth_sample_spacing_m: float = 0.20
    # Rolling local costmap + DWA-style local planner for dynamic obstacles.
    local_costmap_enabled: bool = True
    local_costmap_width_m: float = 4.0
    local_costmap_height_m: float = 4.0
    local_costmap_resolution: float = 0.05
    # Extra soft band past hard clearance for live scan hits. Unset: hard only.
    local_inflation_margin_m: Optional[float] = None
    # Local-window refresh rate (Hz). Independent of ``control_rate_hz`` so the
    # follower tick stays cheap; lidar is typically ~10 Hz anyway.
    local_costmap_rate_hz: float = 10.0
    local_planner_enabled: bool = True
    local_planner_sim_time_s: float = 1.5
    local_planner_activate_cost: int = 200
    local_planner_max_vel_x_mps: float = 0.25
    local_planner_max_vel_x_reverse_m: float = 0.15
    # Backup when local planner spins in place with clear rear space.
    backup_enabled: bool = True
    backup_stuck_time_s: float = 3.0
    backup_dist_m: float = 0.30
    backup_speed_mps: float = 0.12
    backup_rear_clear_m: float = 0.45
    backup_max_attempts: int = 1
    backup_cooldown_s: float = 4.0
    # Wait: stop and wait for a dynamic blocker to clear before the first
    # local replan or DWA peel (people crossing). Brief walk-bys should
    # pause and resume on the same path — not hunt-and-peck. Effective
    # grace is max(recovery_wait_duration_s, replan_local_blocked_time_s).
    recovery_wait_duration_s: float = 2.0
    # Legacy grace before local replan; see recovery_wait_duration_s.
    replan_local_blocked_time_s: float = 0.3
    # Cooldown begins when a blocking plan finishes. Keep short so a failed
    # replan does not freeze the robot for seconds; DWA still peels during
    # the brief wait.
    replan_local_min_period_s: float = 0.5
    # Early blocked-replans: refuse a candidate longer than this × remaining
    # path length so a brief person-block does not take a room-scale loop.
    # After ``replan_allow_long_detour_after_fails`` failed blocked-replans,
    # longer detours are allowed (true static blockage).
    replan_max_early_detour_ratio: float = 1.75
    replan_allow_long_detour_after_fails: int = 2
    # After committing a longer detour, allow this many flips back to a shorter
    # clear corridor per goal (person blocking the long path). Further flips
    # stay banned until the detour itself dies / force-lift.
    detour_short_flip_budget: int = 2
    # Command slew limits (the base has no onboard ramp). Requests to stop
    # translating are never slewed, so stop distances are unaffected.
    max_linear_accel_mps2: float = 0.8
    max_linear_decel_mps2: float = 1.2
    max_angular_accel_rad_s2: float = 2.0
    # After each route waypoint succeeds (robot still), run SLAM
    # ``check_localization`` before departing for the next leg. Mid-nav
    # periodic relocalize defaults off, so drift otherwise rides until idle.
    route_verify_pose: bool = True
    # Mid-nav: when the current scan is a poor explanation of the map at the
    # published pose, stop, run a *local* ``check_localization``, then resume.
    # After two local tries, resume on the published pose — do not abort as
    # ``localization_lost``. A small local shift that clearly beats the
    # published pose is applied even if ``good_match`` is just shy. Uses
    # scan-vs-map residual, not a SLAM match score. Does not turn on
    # periodic relocalize during nav.
    nav_loc_refine_on_disagree: bool = True
    nav_loc_refine_margin_m: float = 0.8
    nav_loc_refine_map_max_m: float = 2.5
    # Legacy alias accepted in config; overall residual no longer uses it.
    nav_loc_refine_lidar_min_m: float = 1.2
    nav_loc_refine_min_frac: float = 0.22
    nav_loc_refine_min_beams: int = 6
    nav_loc_refine_max_tries: int = 2
    # Between refine tries. Was 5 s (felt like a long mid-nav pause); 0.5 s is
    # enough to avoid tick-rate thrash without freezing the drive.
    nav_loc_refine_cooldown_s: float = 0.5
    nav_loc_refine_period_s: float = 0.75
    # Also check after this much travel even if the period has not elapsed.
    nav_loc_refine_check_every_m: float = 2.0
    # After a check that leaves the scan disagreeing (hallway / moved
    # furniture, not drift), wait this far before stopping again. 2 m at
    # cruise speed was a full stop every 4–5 s.
    nav_loc_refine_retry_travel_m: float = 8.0
    # Force-apply a local rematch up to this size when it beats the prior and
    # clears ``apply_min_score``. 2 m / 0.17 twins stay refused.
    nav_loc_refine_apply_max_m: float = 1.0
    nav_loc_refine_apply_max_deg: float = 30.0
    nav_loc_refine_apply_min_score: float = 0.35
    # Pause after SetVelocity(0) so yaw-rate preflight does not skip the check.
    nav_loc_refine_settle_s: float = 0.5
    # SLAM ``localization_state`` ``lost`` mid-goal: stop and keep running the
    # stopped recovery search; fail the goal if still lost after this long.
    nav_loc_lost_fail_s: float = 30.0
    # Stand still this long before an in-place turn that follows driving.
    # Off by default. A walking base (AgiBot X2) can stall when told to turn
    # in place straight out of walking, and turns reliably from standing.
    pivot_settle_s: float = 0.0
    # An in-place turn that does not turn the base is stopped this long and
    # started again, up to ``turn_restarts`` times, before the goal fails.
    turn_restart_pause_s: float = 2.0
    turn_restarts: int = 3

    @classmethod
    def from_dict(cls, d: Mapping) -> "BuiltinNavConfig":
        if not d:
            return cls()
        if "local_inflation_radius_m" in d:
            raise ValueError(
                "local_inflation_radius_m is removed; use clearance_m for the "
                "shared hard buffer and builtin.local_inflation_margin_m for "
                "optional extra soft on live hits"
            )
        overrides: Dict[str, Any] = {
            "local_inflation_margin_m": _optional_positive(
                d.get("local_inflation_margin_m")
            ),
        }
        if "planner" in d:
            overrides["planner"] = normalize_builtin_planner(d.get("planner"))
        if "local_costmap_rate_hz" in d:
            overrides["local_costmap_rate_hz"] = _positive_hz(
                d["local_costmap_rate_hz"], "local_costmap_rate_hz"
            )
        cfg = _dataclass_from_dict(cls, d, overrides=overrides)
        if not 0.0 < cfg.rotate_exit_rad <= cfg.rotate_in_place_rad:
            raise ValueError(
                "builtin.rotate_exit_rad must be above 0 and no larger than "
                "builtin.rotate_in_place_rad"
            )
        return cfg


@dataclass
class Frames:
    map: str = "map"
    odom: str = "odom"
    base_link: str = "base_link"


@dataclass(frozen=True)
class MapSource:
    """One ``maps`` entry: where map ``name`` comes from and where saves go.

    ``source`` (``from``) is a map bundle, a folder or ``.tar.gz`` on the robot,
    usually ``${packages.<name>}`` for a registry archive the machine lists
    under ``packages``; it is copied in once (``src/nav/stores/bundle.py``).
    ``target`` (``to``) is a registry package name, ``"<name>"`` in the
    machine's organization or ``"<org-id>/<name>"``; each ``save_map`` of the
    map uploads a new version of it (``src/nav/stores/publish.py``).
    """

    name: str
    source: Optional[str] = None
    target: Optional[str] = None


def _parse_map_sources(raw: Any) -> List[MapSource]:
    # Imported here: the nav package imports this module.
    from .nav.naming import validate_name
    from .nav.stores.registry import parse_package

    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('\'maps\' must be a list of {"name", "from", "to"} objects')
    out: List[MapSource] = []
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"maps[{i}] must be an object with 'name' and 'from' or 'to'"
            )
        name = validate_name(str(item.get("name") or ""), "map")
        if any(entry.name == name for entry in out):
            raise ValueError(f"maps lists {name!r} twice")
        unknown = sorted(set(item) - {"name", "from", "to"})
        if unknown:
            raise ValueError(f"maps[{i}] ({name}): unknown keys {unknown}")
        source = str(item.get("from") or "").strip() or None
        target = str(item.get("to") or "").strip() or None
        if source is None and target is None:
            raise ValueError(
                f"maps[{i}] ({name}) needs 'from' (a bundle, e.g. "
                f"\"${{packages.{name}-map}}\"), 'to' (a registry package name) or both"
            )
        if source is not None and source.startswith("${"):
            raise ValueError(
                f"maps[{i}] ({name}): {source} was not replaced; list that package "
                "under the machine's 'packages'"
            )
        if target is not None:
            if target.startswith("${"):
                raise ValueError(
                    f"maps[{i}] ({name}): 'to' is a package name such as "
                    f'"{name}-map", not a ${{packages...}} folder'
                )
            parse_package(target)
        out.append(MapSource(name=name, source=source, target=target))
    return out


@dataclass
class SlamConfig:
    base: str
    lidars: List[LidarConfig]
    movement_sensor: Optional[str] = None
    # Optional POSIX shm published by ``viam-labs:nav-stack:wit-imu`` (e.g.
    # ``/viam-imu-wit``). When set, builtin SLAM prefers this over gRPC
    # ``get_readings`` — same pattern as lidar ``shm_name``.
    imu_shm_name: Optional[str] = None
    imu_shm_region_size: int = 4096
    imu_shm_max_age_s: float = 0.5
    # Optional IMU (or other) heading source. When set alongside wheel odometry
    # on ``movement_sensor``, yaw comes from here while translation comes from
    # the movement sensor — useful for skid-steer bases where wheel slip skews
    # turn odometry but straight-line encoder velocity is still useful.
    heading_sensor: Optional[str] = None
    # Yaw (degrees) of the movement sensor's +x axis relative to the robot's
    # forward axis. Omitted: filled from the framesystem with the same
    # Viam Y-forward → nav-stack X-forward conversion as a lidar mount. A
    # Viam +90° yaw whose sensor +X already points forward becomes 0.
    # Set explicitly to override. An IMU mounted rotated -90 deg about +z
    # (its x pointing at the robot's right side) needs -90 here so integrated
    # accel and reported yaw line up with base_link. Applied to velocity/accel
    # vectors and yaw.
    movement_sensor_yaw_deg: float = 0.0
    # Set true when the movement sensor is mounted upside down (flipped about
    # x): yaw, yaw rate, and lateral accel all read with inverted sign. The
    # telltale is the map rotating opposite to the robot (room stamped in a
    # circle while spinning in place). Applied before movement_sensor_yaw_deg.
    movement_sensor_upside_down: bool = False
    # Same mount-yaw correction for the dedicated heading sensor (subtracted
    # from its reported yaw). Set this when heading comes from an IMU that is
    # physically rotated on the chassis.
    heading_sensor_yaw_deg: float = 0.0
    # Negate the dedicated heading sensor's yaw (upside-down heading IMU).
    heading_sensor_invert: bool = False
    # Added to GetPosition yaw only (App arrow vs map PCD). Prefer fixing lidar
    # ``mount.theta`` (see status probe
    # ``nearest_return_bearing_deg``) — a cosmetic ±45 rarely means TF and PCD
    # disagree; more often the Livox +X is off base_link forward.
    map_pose_yaw_offset_deg: float = 0.0
    mode: str = MODE_MAPPING
    # Builtin occupancy SLAM only.
    slam_backend: str = SLAM_BACKEND_BUILTIN
    maps_dir: str = "/root/.viam/nav-stack/maps"
    active_map: Optional[str] = None
    # Maps to copy in once from a bundle and/or save to a registry package
    # (``MapSource``); a map that already exists on the robot is never copied over.
    maps: List[MapSource] = field(default_factory=list)
    # Write ``<map>/last_pose.json`` while running; on localizing restart, seed
    # from it so GetPosition / odom tracking resume near where the module left
    # off (instead of waiting at origin for full-map global_localize).
    persist_pose: bool = True
    # How often to flush pose to disk while tracking (s). Also flushed on
    # set_pose / save_map / stop. 0 = only on those events (no tick writes).
    persist_pose_interval_s: float = 1.0
    # Ignore a saved pose older than this (s). 0 = always accept.
    persist_pose_max_age_s: float = 0.0
    # When a pose was restored from disk, prefer local refine on startup
    # instead of full-map search (avoids yanking a good seed).
    persist_pose_local_refine_on_start: bool = True
    frames: Frames = field(default_factory=Frames)
    # Builtin SLAM tick rate is ``max(scan_rate_hz, odom_rate_hz)`` (scan + odom
    # are read each tick). Defaults keep the historical ~10 Hz loop. Scan
    # matching stays throttled separately (``match_period_s`` ≈ 0.3 s).
    scan_rate_hz: float = 10.0
    odom_rate_hz: float = 10.0
    # Builtin SLAM reads the movement sensor in its own loop at this rate,
    # apart from the SLAM tick, and sums the gyro between real readings. A
    # slow tick (two big point clouds on a busy computer) then no longer
    # stretches one turn-rate sample across half a second. 0 reads once per
    # tick, as before.
    odom_sample_hz: float = 20.0
    # With a movement sensor that reports wheel speed: while the wheels say the
    # robot is still and the gyro shows no real turn, hold the heading and
    # learn the gyro's zero, then take that zero off every reading. A parked
    # robot's heading otherwise creeps with the gyro's bias.
    gyro_still_bias: bool = True
    sensor_read_timeout_s: float = 10.0
    # External-SLAM navigation (navigation-external) poll rates (unused by builtin
    # slam; retained for config compatibility).
    external_pose_rate_hz: float = 10.0
    external_grid_rate_hz: float = 1.5
    external_transform_timeout_s: float = 0.2
    scan_bins: int = 720
    # Merge recent point-cloud frames before /scan projection. Livox Mid-360 and
    # similar non-repetitive 3D lidars need this for stable SLAM input.
    scan_accumulation_s: float = 0.0
    # How IMU dead-reckons forward velocity when wheel encoders are absent.
    # ``accel_only`` integrates only on clear forward accel (Livox carts);
    # ``coast`` keeps velocity at steady speed; ``none`` is yaw-only odom.
    imu_odom_mode: str = IMU_ODOM_COAST
    # Builtin SLAM: track translation by ICP of every scan against recent
    # scans, and only paint scans that matched. Defaults on with
    # ``accel_only`` (no wheel speed); a sample with wheel speed never uses it.
    lidar_odometry: bool = False
    # Builtin SLAM: take the robot's motion from registering each lidar frame
    # against a rolling map of planes (``slam_builtin/plane_odom.py``), with
    # the robot's own odometry as the starting guess. ``auto``: for 3D lidars
    # (point clouds with height); ``on``: for 2D lidars too; ``off``: never.
    plane_odometry: str = "auto"
    # Level each 3D lidar's cloud by the robot's lean (roll and pitch from the
    # movement sensor) before cutting the height band: a robot leaning 5
    # degrees otherwise cuts the floor 2 m ahead into the band (an X2
    # standing). 2D lidars and robots whose movement sensor reports no
    # orientation are unaffected.
    level_3d_clouds: bool = True
    # A movement sensor whose accelerometer and gyro give the lean to level
    # by, instead of the movement sensor's orientation: one on the lidar's own
    # body (an AgiBot X2's ``imu-lidar``) when the odometry's orientation is
    # another body's. ``lean_sensor_mount`` is its axes' (theta, pitch, roll)
    # in base_link, radians; omitted, from the frame system.
    lean_sensor: Optional[str] = None
    lean_sensor_mount: Optional[Tuple[float, float, float]] = None
    # How far either side of the odometry heading a mapping heading recovery
    # may turn the pose. 180: the whole circle, for wheel yaw that can be tens
    # of degrees off after a spin. Lower it for a narrow lidar on a robot with
    # a good gyro: an AgiBot X2's 100-degree scan once fit a wall 120 degrees
    # away and mapping never recovered. 0 turns heading recovery off.
    heading_recover_max_deg: float = 180.0
    # With lidars at more than one height (or one 3D lidar cut into bands),
    # nudge each painted scan a few centimeters to where its best height's
    # walls sit on the map. Off: paint where the pose says (a scan whose walls
    # miss the map is still refused). Turn it off when lidar odometry tracks
    # well and the map is thin: on an AgiBot X2 recording (100-degree view)
    # the nudges fit sparse walls to the wrong place and smeared the map.
    paint_polish: bool = True
    # Ask polled lidars for when each cloud was measured (GetPointCloud
    # ``extra.stamp``) and time scans by it instead of by the read. Drivers
    # that do not stamp are unaffected.
    lidar_capture_stamps: bool = True
    # Record what SLAM reads (each lidar's clouds as sent, odometry, the lean
    # sensor, SLAM's pose), to replay the drive later
    # (``slam_builtin/recorder.py``, ``tools/navstack_recording.py``):
    # ``record`` true records whenever SLAM runs; the ``record_start`` /
    # ``record_stop`` DoCommands turn it on or off until the module restarts.
    # Each recording is a new folder under ``record_dir`` (default:
    # ``recordings`` beside ``maps_dir``). It stops by itself at
    # ``record_max_gb`` or when the disk has under ``record_min_free_gb`` free.
    record: bool = False
    record_dir: Optional[str] = None
    record_max_gb: float = 20.0
    record_min_free_gb: float = 5.0
    # Deprecated alias for ``imu_odom_mode=none``.
    heading_only_odom: bool = False
    # Scan-to-scan lidar odometry; Livox uses loose range-flow hints only.
    lidar_odom_enabled: bool = True
    lidar_odom_range_flow_only: bool = False
    # Stop-and-go mapping bias: only publish /scan after the robot has been
    # still for ``map_when_still_dwell_s``, once per stop. For IMU + Livox carts
    # this yields dense scans and lets SLAM match between pauses.
    # Leave false for MiR / wheel-odom robots (continuous mapping).
    map_when_still: bool = False
    map_when_still_dwell_s: float = 1.0
    map_when_still_linear_speed_m_s: float = 0.02
    map_when_still_yaw_rate_rad_s: float = 0.04
    # Mid-pivot scans every N degrees. Default 0 = only publish when fully
    # stopped (strict stop-and-go; safest against ghost walls with IMU odom).
    map_when_still_yaw_step_deg: float = 0.0
    # Abort dwell if pose drifts more than this while "still" (m / deg).
    map_when_still_max_drift_m: float = 0.03
    map_when_still_max_drift_deg: float = 1.5
    # Soft-correct odom yaw from a long side wall in the pause scan (anti-banana
    # for IMU gyro drift along straight walls). Default on with map_when_still
    # + point-cloud lidars.
    wall_yaw_correction: bool = False
    wall_yaw_min_length_m: float = 2.0
    wall_yaw_max_step_deg: float = 2.0
    wall_yaw_blend: float = 0.5
    # Mapping-time revisit check: periodically match the live scan against the
    # live map near the current pose and, on a strong match that disagrees with
    # odom, shift the odom TF so localization links back to the original area
    # instead of mapping a duplicate corridor. Tiered search: local radius
    # first, wider radius on weak match, full map only as a last resort with a
    # stricter score gate. Default on with map_when_still + point-cloud lidars.
    mapping_revisit_check: bool = False
    mapping_revisit_interval_s: float = 20.0
    mapping_revisit_search_radius_m: float = 5.0
    mapping_revisit_wide_radius_m: float = 12.0
    mapping_revisit_min_score: float = 0.6
    mapping_revisit_max_ray_mae_m: float = 0.8
    # Correct only when the match is meaningfully away from the current pose
    # (below = normal jitter) and not absurdly far (above = likely false match).
    mapping_revisit_min_shift_m: float = 1.0
    mapping_revisit_min_shift_deg: float = 10.0
    # Hard base cap. Soft excess (below) lets a strong match a bit past the
    # base through — a 10.5 m rejoin used to die on a hard 10.0 m ceiling.
    mapping_revisit_max_shift_m: float = 12.0
    # Extra meters allowed as the match score rises above min_score, up to
    # max_shift_m + soft. 0 disables the soft band.
    mapping_revisit_max_shift_soft_m: float = 3.0
    # Full-map fallback needs a stronger score: self-similar offices produce
    # convincing wrong corridors at map scale.
    # Off: a mapping revisit already has a pose, so a weak local match stays
    # local. Full-map is for having no pose at all.
    mapping_revisit_full_map_fallback: bool = False
    mapping_revisit_full_map_min_score: float = 0.75
    # Multi-height-slice verification: accumulate sparse per-band grids from
    # pause scans (3D lidar only) and veto a revisit correction whose pose
    # disagrees with any band that has reference data there. The occupancy map
    # only holds the primary z-band silhouette — desk clutter is self-similar
    # in that band, but head-height structure rarely is.
    mapping_revisit_slice_verify: bool = True
    # Extra bands beyond the primary scan band, [z_min, z_max] in base_link
    # meters. Defaults: knee band below typical desk clutter, head band above.
    mapping_revisit_slice_bands: List = field(
        default_factory=lambda: [[0.15, 0.45], [1.6, 2.4]]
    )
    mapping_revisit_slice_min_hit_rate: float = 0.4
    mapping_revisit_slice_resolution_m: float = 0.15
    # Pause keyframes: store 2D endpoints + height slices on every accepted
    # map_when_still /scan publish, then match against them when occupancy
    # revisit scores are weak (different stop pose/angle than first visit).
    mapping_revisit_keyframes: bool = True
    mapping_revisit_keyframe_min_spacing_m: float = 0.5
    mapping_revisit_keyframe_min_spacing_deg: float = 20.0
    mapping_revisit_keyframe_max: int = 250
    mapping_revisit_keyframe_match_tol_m: float = 0.3
    mapping_revisit_keyframe_min_score: float = 0.55
    # Builtin SLAM: rebuild the occupancy grid from the keyframe pose graph when
    # mapping_revisit corrects pose drift (eliminates duplicate corridor smear).
    builtin_rebuild_map_on_revisit: bool = True
    # Pose-graph keyframe nodes kept per mapping session (~node_spacing_m
    # apart). Past this, loop closure stops for the session; the map is kept.
    builtin_mapping_keyframe_max: int = 2000
    # Builtin SLAM automatic loop closure while mapping: match recent scans
    # against a submap of older keyframes only (not the live grid, which
    # already holds the drifted copy), add a pose-graph edge, optimize, and
    # re-render the map from the corrected keyframes.
    builtin_loop_closure: bool = True
    builtin_loop_node_spacing_m: float = 0.5
    builtin_loop_node_spacing_deg: float = 20.0
    builtin_loop_scans_per_node: int = 2
    # Path length that must separate a keyframe from the robot before it
    # counts as "old" geometry for loop detection.
    builtin_loop_min_travel_m: float = 6.0
    builtin_loop_search_radius_m: float = 4.0
    builtin_loop_search_window_m: float = 8.0
    builtin_loop_search_window_deg: float = 45.0
    # On a long return the corridors should stay roughly parallel. A 22° snap
    # over a 60 m loop shears the map; this floor is the yaw cap as gap → ∞.
    # Short loops still use up to ``builtin_loop_search_window_deg``.
    builtin_loop_max_yaw_long_gap_deg: float = 8.0
    builtin_loop_min_score: float = 0.55
    builtin_loop_check_interval_s: float = 2.0
    # Two agreeing detections must land within this window; past it the
    # pending match is dropped so ``pending`` cannot sit true forever.
    builtin_loop_pending_max_s: float = 8.0
    builtin_loop_pending_max_tries: int = 4
    # Newest nodes moved by one optimization (older ones stay fixed).
    builtin_loop_max_window_nodes: int = 900
    # Save the keyframe pose graph (``keyframes.npz``) with map.pgm so a later
    # mapping session reloads it and repair can re-solve old geometry.
    builtin_save_keyframes: bool = True
    # Mid-session map-health heal: track sustained ghost hotspots, tighten
    # revisit while tearing, and auto ``clear_region`` when a mature map stays
    # ``degrading`` near the robot long enough (see persist / keyframe / near
    # gates — early noisy health must not wipe a fresh map).
    map_health_auto_heal: bool = True
    map_health_auto_clear: bool = True
    map_health_hotspot_persist_n: int = 6
    map_health_hotspot_match_m: float = 3.0
    map_health_auto_clear_pad_m: float = 2.5
    map_health_auto_clear_cooldown_s: float = 90.0
    map_health_auto_clear_min_keyframes: int = 40
    map_health_auto_clear_near_m: float = 6.0
    # After save_map while mapping, re-detect loops over the whole graph in the
    # background and apply only if the map was torn and gets clearly healthier.
    builtin_repair_on_save: bool = True
    builtin_repair_max_s: float = 600.0
    # start_localizing / start_mapping on the map a repair is still working
    # on waits this long for it to land; past that the repair is cancelled.
    # A repair whose own pace shows it cannot finish in this time is cancelled
    # at once instead of after the wait.
    builtin_repair_switch_wait_s: float = 120.0
    # Allow mapping revisit / loop-closure corrections while the robot is
    # moving. Default on for continuous-scan backends (builtin); off when
    # map_when_still is on, where odom TF shifts mid-hop are unsafe.
    mapping_revisit_while_moving: bool = False
    # Even with while_moving, skip corrections above this yaw rate — spinning
    # motion-distorts the scan and hallway matches are unreliable.
    mapping_revisit_max_yaw_rate_rad_s: float = 0.35
    # Safety cutoff for the SLAM/publish scan path: if mir-base reports a scan
    # cache age (get_laser_scan ``age_s``) above this, the bridge skips publishing
    # it rather than feeding SLAM a misregistered scan. Accurate age-based
    # stamping handles normal latency; this only guards genuinely stale data.
    scan_max_age_s: float = 2.0
    # How body twist (vx forward, vy lateral) maps to the Viam base SetVelocity axes.
    base_velocity_convention: str = BASE_VELOCITY_VIAM
    # Axes of the movement sensor's GetLinearVelocity when they differ from the
    # base's (an AgiBot X2's leg odometry reports +x forward; its base drives on
    # linear.y). Empty: the same as ``base_velocity_convention``.
    movement_sensor_velocity_convention: str = ""
    # Take the movement sensor's own pose (GetPosition, its latitude/longitude
    # carrying map y/x, and GetOrientation's heading) instead of adding up its
    # velocities: for a sensor that is odometry already, such as lidar-inertial
    # odometry (viam:agibot:x2-lio). Off: velocities, as for wheels and legs.
    movement_sensor_pose: bool = False
    map: MapSettings = field(default_factory=MapSettings)
    slam_params: Mapping = field(default_factory=dict)
    # Automatically run global_localize shortly after starting in localizing mode.
    global_localize_on_start: bool = True
    global_localize_on_start_delay_s: float = 4.0
    # Max time to wait for slam + scans + map to become usable before the
    # startup auto-localize runs (slow networks can take tens of seconds).
    global_localize_on_start_readiness_timeout_s: float = 90.0
    global_localize_on_start_options: Mapping = field(
        default_factory=lambda: {
            "full_map": True,
            "map_source": "live",
            # No coarse grid here: the search sizes it from its hit tolerance
            # (about 15 cm / 4° on a 5 cm map). 35 cm / 10° still dropped the
            # true pose from the coarse winner set in about half of office
            # searches.
            "ray_weight": 0.55,
            "ray_refine_candidates": 48,
        }
    )
    global_localize_on_start_refine: bool = True
    global_localize_on_start_refine_delay_s: float = 8.0
    global_localize_on_start_refine_max_passes: int = 3
    global_localize_on_start_target_score: float = 0.7
    global_localize_on_start_target_ray_mae_m: float = 0.4
    global_localize_on_start_post_apply_refine: bool = True
    global_localize_on_start_post_apply_refine_delay_s: float = 8.0
    global_localize_on_start_post_apply_refine_options: Mapping = field(
        default_factory=lambda: {"map_source": "live"}
    )
    global_localize_on_start_refine_options: Mapping = field(
        default_factory=lambda: {
            "full_map": False,
            "map_source": "live",
            "local_yaw_window_deg": 120.0,
            "search_radius_m": 6.0,
        }
    )
    # Lost filter (localizing mode only): a particle filter over the whole map
    # that finds a robot with no pose, as it drives, and checks in the
    # background when the scans stop fitting (slam_builtin/lost_filter.py).
    lost_filter: bool = True
    lost_filter_rate_hz: float = 10.0
    # Localizing mode: track by a local fit of each scan to the walls from the
    # pose odometry predicts; the grid search only proposes, and corrections
    # stay within how far odometry can have drifted (slam_builtin/engine.py,
    # scan_match.fine_fit). Off: the grid search's best score places the pose.
    fine_match: bool = True
    # With ``fine_match``: learn the scans' delay and the wheel odometry's
    # scale from the fits while localizing, use them once two full turns'
    # worth of good fits agree, and keep them in ``maps_dir`` for the next
    # start (slam_builtin/calibration.py).
    sensor_calibration: bool = True
    # With ``fine_match``: weigh each fit against how far odometry can have
    # drifted since the pose was last confirmed (a Kalman gain), instead of
    # taking a fixed share of it, so a run of scans pulled one way by moved
    # furniture or people cannot walk a confirmed pose off; large corrections
    # far outside that uncertainty wait until it widens (slam_builtin/engine.py).
    fine_kalman: bool = True
    # Periodic localization drift watchdog (localizing mode only). Runs a cheap
    # local scan-match on an interval and re-localizes when pose has drifted.
    periodic_relocalize: bool = True
    periodic_relocalize_interval_s: float = 20.0
    # While navigating, score less often so matches are not taken mid-whip on
    # motion-distorted scans (still frequent enough to catch soft loc).
    periodic_relocalize_nav_interval_s: float = 25.0
    # Soft loc with no large jump: hold drive briefly, then resume on the
    # published pose (odom continuity). 0 = hold until quality recovers.
    # Mid-nav refine refuses hallway-sized jumps (``refused_large``) instead
    # of sticky ``nav_hold``. Periodic large-jump holds are unchanged.
    periodic_relocalize_soft_hold_max_s: float = 20.0
    # Skip a cycle when |yaw rate| is above this (rad/s) — spinning scans smear.
    periodic_relocalize_max_yaw_rate_rad_s: float = 0.35
    # Skip when the latest lidar age exceeds this (s). 0 disables. Matches the
    # builtin SLAM match path's tight age clamp.
    periodic_relocalize_max_scan_age_s: float = 0.75
    # Below this match score, or above this ray MAE (m), the local match is not
    # trusted and the pose is left alone. A full-map search runs only when
    # there is no published pose.
    # ray MAE default is deliberately generous: on real robots a correctly
    # localized pose still has ~0.5-0.9 m ray MAE (lidar noise, map resolution,
    # partial coverage), so a tighter gate makes the routine drift-correction path
    # never fire and drift only gets caught after nav degrades into a recovery.
    periodic_relocalize_min_score: float = 0.5
    periodic_relocalize_max_ray_mae_m: float = 1.0
    # When a full-map match does run (no published pose), apply it once the
    # score clears this floor, ignoring the ray_mae gate. A known pose stays
    # on the local window even if nav is recovering.
    periodic_relocalize_recovery_min_score: float = 0.45
    periodic_relocalize_min_shift_m: float = 0.2
    periodic_relocalize_min_shift_deg: float = 10.0
    # Large automatic pose jumps (periodic relocalize, mapping revisit, seed /
    # startup localize) must agree across N matches before apply. Manual
    # ``relocalize`` and idle ``apply: true`` bypass this gate. Mid-nav
    # force-apply is still capped by ``localize_mid_nav_apply_max_*`` so a
    # refine re-match cannot teleport the cart into a wall.
    localize_jump_confirm_count: int = 2
    localize_jump_agree_m: float = 0.4
    localize_jump_agree_deg: float = 15.0
    localize_jump_large_m: float = 0.75
    localize_jump_large_deg: float = 25.0
    # With ``movement_sensor_pose``: a jump from the periodic relocalize or
    # the mapping revisit check counts its confirmations only from places at
    # least this far apart or turned this much from each other (and a jump
    # needs confirming from 0.5 m / 10 degrees, below the large_* above).
    localize_jump_view_m: float = 0.5
    localize_jump_view_deg: float = 20.0
    # While a goal is active, never apply (even with ``apply: true``) a jump
    # past this size. Matches ``nav_loc_refine_apply_max_*`` — hallway-scale
    # snaps stay ``refused_large`` so nav can stop / refine / abort instead.
    localize_mid_nav_apply_max_m: float = 1.0
    localize_mid_nav_apply_max_deg: float = 30.0
    # One stopped recovery (base already halted for bad loc) may apply a larger
    # *trusted* match so nav can fix once and keep going instead of stop/go.
    # Weak / ambiguous peaks still stay refused.
    localize_stopped_recovery_max_m: float = 3.0
    localize_stopped_recovery_max_deg: float = 90.0
    localize_stopped_recovery_min_score: float = 0.45
    # Recoveries no longer force a full-map search while a pose exists. The
    # count still keeps a halted goal off the tight parked window.
    periodic_relocalize_nav_recoveries_threshold: int = 2
    # Kept for existing configs. The watchdog no longer escalates a weak local
    # match to full-map while a pose exists.
    periodic_relocalize_full_map_on_low_quality: bool = False
    periodic_relocalize_during_navigation: bool = False
    # If startup global_localize is still running this long (s), cancel it so
    # the drift watchdog can take over. A restored-pose startup that already
    # has a weak scan score is released sooner (see the local grace in
    # ``_maybe_bypass_startup_localize``). 0 disables the hard cap.
    periodic_relocalize_bypass_startup_after_s: float = 45.0
    # While still, a tick match score at/below this marks the published pose
    # unexplained. The watchdog then tries the 1 m parked window. It does not
    # start a full-map search while that pose exists. Default 0 catches
    # "scan does not explain pose".
    periodic_relocalize_still_bad_score: float = 0.0
    # While parked and the published pose does not explain the scan, try the
    # UI auto-refine window. Same 1 m radius and
    # apply floors as ``set_initial_pose`` refine. Yaw stays inside ±45° so
    # a tracking pose cannot lock the opposite heading. Lost and still runs
    # the button itself: 1 m and a full turn, ambiguous peak allowed.
    periodic_relocalize_parked_radius_m: float = 1.0
    periodic_relocalize_parked_yaw_window_deg: float = 90.0
    periodic_relocalize_parked_min_score: float = 0.22
    periodic_relocalize_parked_max_ray_mae_m: float = 1.5
    periodic_relocalize_parked_max_deg: float = 45.0
    # Run global_localize / ray scoring in a dedicated subprocess so the
    # matcher's Python loops do not hold this process's GIL (which starved the
    # nav control tick and wheel-odom reads). Falls back in-process on error.
    localize_subprocess: bool = True
    periodic_relocalize_options: Mapping = field(
        default_factory=lambda: {
            "full_map": False,
            "map_source": "live",
            "search_radius_m": 3.0,
            "auto_full_map_fallback": False,
        }
    )
    # Drop point-cloud hits whose base_link XY lies inside the robot box (a
    # stand or mast on the chassis). A return the same distance in front of
    # the body is kept. Off until a footprint is known. Each of
    # ``footprint_length_m`` / ``footprint_width_m`` (metres, +X forward, +Y
    # left) overrides that side of the base framesystem box; ``robot_radius``
    # covers what is still unknown (see ``resolve_footprint``).
    crop_inside_footprint: bool = True
    footprint_length_m: Optional[float] = None
    footprint_width_m: Optional[float] = None
    robot_radius: Optional[float] = None
    # Builtin simulation: raycast floorplan + in-process SimSensors (see ``sim``).
    sim: SimConfig = field(default_factory=SimConfig)
    # ---- Vision (RGB-D side-channel) --------------------------------------
    # Camera keyframes for lost-pose recovery, and a person mask while
    # mapping. Off by default. When enabled, each name in ``vision_cameras``
    # must match an existing ``lidars[]`` entry with ``obstacles_only: true``
    # and ``cloud_frame: camera_optical`` (the RealSense depth cams already
    # used for avoidance). Mount comes from that entry.
    vision_enabled: bool = False
    vision_cameras: List[str] = field(default_factory=list)
    # One vision camera at 2 Hz. Two RealSense cameras faster than this
    # starved nav; round-robin still runs one camera per tick.
    vision_rate_hz: float = 2.0
    vision_dinov2_onnx: str = ""
    vision_yolo_onnx: str = ""
    vision_head_onnx: str = ""  # optional site-finetuned projection head
    vision_synthetic: bool = False  # bench/tests without ONNX weights
    # Square letterbox side for DINOv2 ONNX (must match the exported model).
    vision_input_size: int = 448
    # Kill switch: never move the pose from vision (keyframes are still
    # stored). Prefer leaving this false — mapping vs localizing is gated in
    # code so you do not need to retune when switching modes.
    vision_survey_only: bool = False
    # Lost-pose recovery (src/semantic/relocalize.py): camera keyframes stored
    # while mapping propose places, and the lidar scan search decides. Runs
    # only while localizing, lost, and standing still. On the LILocBench
    # office it placed 26-38% of kidnapped frames per attempt in changed
    # scenes (0-2% wrong) where the whole-map lidar search placed 14-27%. In
    # an unchanged scene the lidar alone placed 99% and this path 74%.
    vision_recovery: bool = True
    vision_recovery_cooldown_s: float = 2.0
    # VLAD place index (superseded by ``vision_recovery`` keyframes; its top
    # guess was the true place for 26-60% of LILocBench frames against 66-71%
    # for the keyframe patch match). Off by default.
    vision_place_enabled: bool = False
    # A keyframe (place index and recovery alike) every this much travel or turn.
    vision_place_keyframe_min_gap_m: float = 0.75
    vision_place_keyframe_min_gap_deg: float = 25.0
    vision_place_vocab_size: int = 32
    vision_place_pca_dim: int = 128
    vision_place_min_keyframes_to_fit: int = 8
    # Coarse relocalization from top VLAD hit (force=False). Applies only when
    # localization_state is lost/unknown — never as continuous drift correction.
    # Mapping builds the index but does not apply (avoids whole-map shifts).
    # Off by default with the index above.
    vision_place_retrieval: bool = False
    # Weak scores (~0.45–0.50) are ambiguous corridor twins; keep the floor high.
    vision_place_min_score: float = 0.55
    # Retained for config compat; lost-only apply drops relative jump caps
    # (current pose is untrusted). Large jumps still need a stronger score.
    vision_place_max_jump_m: float = 0.75
    vision_place_max_jump_deg: float = 25.0
    # Top hit must beat 2nd by this much or the place teleport is refused
    # (corridor twin).
    vision_place_min_score_margin: float = 0.08
    # Jumps above this require an even stronger score (see supervisor).
    vision_place_large_jump_m: float = 0.40
    vision_place_large_jump_min_score: float = 0.75
    vision_place_cooldown_s: float = 3.0
    # One camera per tick (round-robin) when multiple vision_cameras are set.
    vision_round_robin: bool = True
    # Detector for the person mask. Empty detector_classes → the class list
    # next to the ONNX file, else COCO-80 names (standard YOLOv8). For a
    # custom YOLO-World ONNX, set detector_classes to the prompt list used at
    # export. Open-vocab scores run lower than COCO YOLOv8; keep the floor soft.
    vision_yolo_conf: float = 0.10
    vision_detector_classes: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Mapping) -> "SlamConfig":
        sim = SimConfig.from_dict(d.get("sim", {}) or {})
        lidars_raw = d.get("lidars") or ([d["lidar"]] if d.get("lidar") else [])
        if not lidars_raw:
            if sim.enabled:
                # Placeholder lidar config for scan_bins/range; not a Viam Camera dep.
                lidars_raw = [
                    {
                        "name": "sim-lidar",
                        "min_range": sim.range_min,
                        "max_range": sim.range_max,
                    }
                ]
            else:
                raise ValueError("at least one lidar is required ('lidars' or 'lidar')")
        lidars = [LidarConfig.from_dict(x) for x in lidars_raw]
        vision_enabled = bool(d.get("vision_enabled", False))
        vision_cameras_raw = d.get("vision_cameras") or []
        if isinstance(vision_cameras_raw, str):
            vision_cameras = (
                [vision_cameras_raw.strip()] if vision_cameras_raw.strip() else []
            )
        else:
            vision_cameras = [
                str(name).strip() for name in vision_cameras_raw if str(name).strip()
            ]
        if vision_enabled and vision_cameras:
            by_name = {lidar.name: lidar for lidar in lidars}
            for name in vision_cameras:
                lidar = by_name.get(name)
                if lidar is None:
                    raise ValueError(
                        f"vision_cameras entry {name!r} must match a lidars[] name"
                    )
                if not lidar.obstacles_only:
                    raise ValueError(
                        f"vision camera {name!r} must have obstacles_only=true "
                        "(a depth camera, not a lidar SLAM paints from)"
                    )
                if lidar.cloud_frame != CLOUD_FRAME_CAMERA_OPTICAL:
                    raise ValueError(
                        f"vision camera {name!r} must use "
                        f"cloud_frame={CLOUD_FRAME_CAMERA_OPTICAL!r}"
                    )
        elif vision_enabled and not vision_cameras:
            raise ValueError(
                "vision_enabled requires at least one vision_cameras entry"
            )
        footprint = resolve_footprint(d)
        if bool(d.get("crop_inside_footprint", True)):
            stamp_lidar_footprint(lidars, footprint)
        slam_lidars = [lidar for lidar in lidars if not lidar.obstacles_only]
        if not slam_lidars:
            raise ValueError(
                "at least one lidar must have obstacles_only=false "
                "(needed for SLAM matching/mapping)"
            )
        mode = d.get("mode", MODE_MAPPING)
        if mode not in SLAM_MODES:
            raise ValueError(f"mode must be one of {sorted(SLAM_MODES)}")
        slam_backend = str(
            d.get("slam_backend", SLAM_BACKEND_BUILTIN) or SLAM_BACKEND_BUILTIN
        )
        if slam_backend not in SLAM_BACKENDS:
            raise ValueError(
                f"slam_backend must be {SLAM_BACKEND_BUILTIN!r}, got {slam_backend!r}"
            )
        if sim.enabled and slam_backend != SLAM_BACKEND_BUILTIN:
            raise ValueError(
                f"sim.enabled requires slam_backend=builtin (got {slam_backend!r})"
            )
        convention = d.get("base_velocity_convention", BASE_VELOCITY_VIAM)
        if convention not in BASE_VELOCITY_CONVENTIONS:
            raise ValueError(
                f"base_velocity_convention must be one of {sorted(BASE_VELOCITY_CONVENTIONS)}"
            )
        # Normalize legacy ``mir`` to the canonical Y-forward name.
        if convention == BASE_VELOCITY_MIR:
            convention = BASE_VELOCITY_VIAM
        sensor_convention = str(d.get("movement_sensor_velocity_convention") or "")
        if sensor_convention and sensor_convention not in BASE_VELOCITY_CONVENTIONS:
            raise ValueError(
                "movement_sensor_velocity_convention must be one of "
                f"{sorted(BASE_VELOCITY_CONVENTIONS)}"
            )
        if sensor_convention == BASE_VELOCITY_MIR:
            sensor_convention = BASE_VELOCITY_VIAM
        # Prefer slam-level convention for the sim world when not overridden in sim{}.
        if "base_velocity_convention" not in (d.get("sim") or {}):
            sim = SimConfig(
                enabled=sim.enabled,
                world_name=sim.world_name,
                map_path=sim.map_path,
                seed_x=sim.seed_x,
                seed_y=sim.seed_y,
                seed_theta=sim.seed_theta,
                scan_bins=sim.scan_bins,
                range_min=sim.range_min,
                range_max=sim.range_max,
                base_velocity_convention=convention,
            )
        frames_d = d.get("frames", {}) or {}
        # Point-cloud SLAM defaults follow mapping sensors only — an
        # obstacles_only depth cam must not flip Livox-style tuning on/off.
        all_point_cloud = bool(slam_lidars) and all(
            lidar.scan_source == LIDAR_SCAN_POINT_CLOUD for lidar in slam_lidars
        )
        imu_odom_mode = str(
            d.get(
                "imu_odom_mode",
                IMU_ODOM_ACCEL_ONLY if all_point_cloud else IMU_ODOM_COAST,
            )
        )
        if imu_odom_mode not in IMU_ODOM_MODES:
            raise ValueError(f"imu_odom_mode must be one of {sorted(IMU_ODOM_MODES)}")
        heading_only_odom = bool(d.get("heading_only_odom", False))
        if heading_only_odom:
            imu_odom_mode = IMU_ODOM_NONE
        # Top-level ``resolution`` / ``max_laser_range`` fill in when the nested
        # block omits them (nested wins on conflict).
        stb_raw = dict(d.get("map") or {})
        for key in ("resolution", "max_laser_range"):
            if key in d and key not in stb_raw:
                stb_raw[key] = d[key]
        slam_params_raw = dict(d.get("slam_params", {}) or {})
        if all_point_cloud:
            max_lidar_range = max(lidar.max_range for lidar in slam_lidars)
            # Real travel gates matter for Livox: with minimum_travel_* at 0,
            # SLAM would otherwise scan-match every noisy non-repetitive frame while
            # parked and imprints walls at slightly different poses each time.
            stb_raw.setdefault("minimum_travel_distance", 0.15)
            stb_raw.setdefault("minimum_travel_heading", 0.12)
            stb_raw.setdefault("max_laser_range", max_lidar_range)
            slam_params_raw.setdefault("minimum_time_interval", 0.3)
            # Keep the correlation search modest: a wide window lets the
            # matcher jump between self-similar noise minima (ghost walls).
            slam_params_raw.setdefault("correlation_search_space_dimension", 0.6)
            slam_params_raw.setdefault("link_scan_maximum_distance", 2.5)
            if heading_only_odom:
                stb_raw["minimum_travel_distance"] = 0.0
                stb_raw["minimum_travel_heading"] = 0.0
        # Default off for MiR (get_laser_scan + wheel odom). Opt-in for Livox /
        # point-cloud carts that lack reliable translation odometry.
        map_when_still = bool(d.get("map_when_still", False))
        if map_when_still and all_point_cloud:
            # Scans arrive only at stops; the bridge already rate-limits.
            # Builtin SLAM uses odom as the scan-match prior —
            # ``use_odometry`` / ``use_tf_scan_transformation`` are NOT real
            # Legacy toolbox params were no-ops here. Widen the correlative angular
            # search: default coarse_search_angle_offset is only ~±20°, so a
            # 45–180° pivot between pauses imprints rotated ghost walls.
            user_sp = dict(d.get("slam_params", {}) or {})
            stb_raw["minimum_travel_distance"] = 0.0
            stb_raw["minimum_travel_heading"] = 0.0
            if "minimum_time_interval" not in user_sp:
                slam_params_raw["minimum_time_interval"] = 0.0
            if "correlation_search_space_dimension" not in user_sp:
                # ~1 m hops; 2.0 let sequential links latch onto neighbors.
                slam_params_raw["correlation_search_space_dimension"] = 1.0
            if "link_scan_maximum_distance" not in user_sp:
                slam_params_raw["link_scan_maximum_distance"] = 3.0
            if "link_match_minimum_response_fine" not in user_sp:
                # Reject weak false peaks (wide angular search ghosts rooms).
                slam_params_raw["link_match_minimum_response_fine"] = 0.25
            # Gyro provides the yaw prior — search ±~30°, not ±180°. Wider than
            # stock ±20° so inter-hop pivots still match; ±45°+ re-orients rooms.
            slam_params_raw["coarse_search_angle_offset"] = float(
                user_sp.get("coarse_search_angle_offset", 0.52)
            )
            slam_params_raw["coarse_angle_resolution"] = float(
                user_sp.get("coarse_angle_resolution", 0.0349)
            )
            slam_params_raw["use_response_expansion"] = bool(
                user_sp.get("use_response_expansion", True)
            )
            # Prefer stock-ish loop closure: chain_size=3 + 12 m search accepted
            # false corridors in self-similar desk spaces (ghost/warp maps).
            # Search a bit farther than stock 3 m for IMU XY drift, but keep
            # stock chain length and strong loop response thresholds.
            if "loop_match_minimum_chain_size" not in user_sp:
                slam_params_raw["loop_match_minimum_chain_size"] = 10
            if "loop_search_maximum_distance" not in user_sp:
                slam_params_raw["loop_search_maximum_distance"] = 5.0
            if "loop_search_space_dimension" not in user_sp:
                slam_params_raw["loop_search_space_dimension"] = 8.0
            if "loop_match_minimum_response_coarse" not in user_sp:
                slam_params_raw["loop_match_minimum_response_coarse"] = 0.35
            if "loop_match_minimum_response_fine" not in user_sp:
                slam_params_raw["loop_match_minimum_response_fine"] = 0.45
            if "do_loop_closing" not in user_sp:
                slam_params_raw["do_loop_closing"] = True
            if "angle_variance_penalty" not in user_sp:
                # Keep gyro prior meaningful; low values let matches flip rooms.
                slam_params_raw["angle_variance_penalty"] = 1.0
        map_when_still_dwell_s = float(d.get("map_when_still_dwell_s", 1.0))
        map_when_still_yaw_step_deg = float(d.get("map_when_still_yaw_step_deg", 0.0))
        default_accum = (
            max(0.6, map_when_still_dwell_s)
            if map_when_still and all_point_cloud
            else (0.3 if all_point_cloud and not heading_only_odom else 0.0)
        )
        lidar_odom_enabled = bool(
            d.get(
                "lidar_odom_enabled",
                all_point_cloud and not map_when_still,
            )
        )
        lidar_odom_range_flow_only = bool(
            d.get("lidar_odom_range_flow_only", all_point_cloud)
        )
        wall_yaw_correction = bool(
            d.get(
                "wall_yaw_correction",
                map_when_still and all_point_cloud,
            )
        )
        mapping_revisit_check = bool(
            d.get(
                "mapping_revisit_check",
                (map_when_still and all_point_cloud)
                or (slam_backend == SLAM_BACKEND_BUILTIN and mode == MODE_MAPPING),
            )
        )
        map_health_auto_heal = bool(
            d.get(
                "map_health_auto_heal",
                slam_backend == SLAM_BACKEND_BUILTIN and mode == MODE_MAPPING,
            )
        )
        # Follow heal by default, but only after the engine's maturity /
        # keyframe / near-robot gates — not the old "clear in seconds" path.
        map_health_auto_clear = bool(
            d.get("map_health_auto_clear", map_health_auto_heal)
        )
        mapping_revisit_while_moving = bool(
            d.get(
                "mapping_revisit_while_moving",
                # Continuous scanning: safe to correct mid-drive. map_when_still
                # publishes sparse stop scans and shifts odom TF — keep parked.
                (not map_when_still)
                and (slam_backend == SLAM_BACKEND_BUILTIN or not all_point_cloud),
            )
        )
        heading_sensor = d.get("heading_sensor")
        if "imu_shm_name" in d:
            raw_imu = d.get("imu_shm_name")
            imu_shm_name = str(raw_imu).strip() or None if raw_imu else None
        elif heading_sensor:
            # Prefer wit-imu POSIX shm over gRPC heading (keeps the shared
            # module event loop free for Base.SetVelocity during nav).
            imu_shm_name = default_imu_shm_name(str(heading_sensor))
        else:
            imu_shm_name = None
        frames_default = Frames()
        overrides: Dict[str, Any] = {
            "base": d["base"],
            "lidars": lidars,
            "footprint_length_m": footprint.length_m,
            "footprint_width_m": footprint.width_m,
            "robot_radius": footprint.radius_m,
            "movement_sensor": d.get("movement_sensor"),
            "imu_shm_name": imu_shm_name,
            "heading_sensor": heading_sensor,
            "mode": mode,
            "slam_backend": slam_backend,
            "active_map": d.get("active_map"),
            "maps": _parse_map_sources(d.get("maps")),
            "frames": Frames(
                map=frames_d.get("map", frames_default.map),
                odom=frames_d.get("odom", frames_default.odom),
                base_link=frames_d.get("base_link", frames_default.base_link),
            ),
            "scan_accumulation_s": float(d.get("scan_accumulation_s", default_accum)),
            "imu_odom_mode": imu_odom_mode,
            "lidar_odometry": bool(
                d.get("lidar_odometry", imu_odom_mode == IMU_ODOM_ACCEL_ONLY)
            ),
            "plane_odometry": _plane_odometry_mode(d.get("plane_odometry", "auto")),
            "level_3d_clouds": bool(d.get("level_3d_clouds", True)),
            "lean_sensor": str(d.get("lean_sensor") or "") or None,
            "lean_sensor_mount": _lean_sensor_mount(d.get("lean_sensor_mount")),
            "heading_recover_max_deg": _heading_recover_max_deg(
                d.get("heading_recover_max_deg", 180.0)
            ),
            "paint_polish": bool(d.get("paint_polish", True)),
            "lidar_capture_stamps": bool(d.get("lidar_capture_stamps", True)),
            "record": bool(d.get("record", False)),
            "record_dir": _record_dir(d.get("record_dir")),
            "record_max_gb": _record_gb(
                "record_max_gb", d.get("record_max_gb", 20.0), above_zero=True
            ),
            "record_min_free_gb": _record_gb(
                "record_min_free_gb", d.get("record_min_free_gb", 5.0)
            ),
            "heading_only_odom": heading_only_odom,
            "lidar_odom_enabled": lidar_odom_enabled,
            "lidar_odom_range_flow_only": lidar_odom_range_flow_only,
            "map_when_still": map_when_still,
            "map_when_still_dwell_s": map_when_still_dwell_s,
            "map_when_still_yaw_step_deg": map_when_still_yaw_step_deg,
            "wall_yaw_correction": wall_yaw_correction,
            "mapping_revisit_check": mapping_revisit_check,
            "mapping_revisit_while_moving": mapping_revisit_while_moving,
            "map_health_auto_heal": map_health_auto_heal,
            "map_health_auto_clear": map_health_auto_clear,
            "base_velocity_convention": convention,
            "movement_sensor_velocity_convention": sensor_convention,
            "movement_sensor_pose": bool(d.get("movement_sensor_pose", False)),
            "map": MapSettings.from_dict(stb_raw),
            "slam_params": slam_params_raw,
            # Sim seeds SLAM pose from sim.seed_*; startup global_localize is
            # optional and off by default (avoids fighting the ground-truth seed).
            "global_localize_on_start": bool(
                d.get("global_localize_on_start", not sim.enabled)
            ),
            "sim": sim,
            "vision_enabled": vision_enabled,
            "vision_cameras": vision_cameras,
        }
        if "vision_rate_hz" in d:
            overrides["vision_rate_hz"] = _positive_hz(
                d["vision_rate_hz"], "vision_rate_hz"
            )
        if "scan_rate_hz" in d:
            overrides["scan_rate_hz"] = _positive_hz(d["scan_rate_hz"], "scan_rate_hz")
        if "odom_rate_hz" in d:
            overrides["odom_rate_hz"] = _positive_hz(d["odom_rate_hz"], "odom_rate_hz")
        if "gyro_still_bias" in d:
            overrides["gyro_still_bias"] = bool(d["gyro_still_bias"])
        if "odom_sample_hz" in d:
            sample_hz = float(d["odom_sample_hz"])
            if not 0.0 <= sample_hz <= 100.0:
                raise ValueError("odom_sample_hz must be 0 (off) to 100")
            overrides["odom_sample_hz"] = sample_hz
        if "mapping_revisit_slice_bands" in d:
            overrides["mapping_revisit_slice_bands"] = [
                [float(pair[0]), float(pair[1])]
                for pair in d["mapping_revisit_slice_bands"]
            ]
        # Empty mapping blocks fall back to field defaults (same as ``x or default``).
        defs = _config_field_defaults(cls)
        for key in (
            "global_localize_on_start_options",
            "global_localize_on_start_post_apply_refine_options",
            "global_localize_on_start_refine_options",
            "periodic_relocalize_options",
        ):
            if key in d:
                overrides[key] = d[key] or defs[key]
        return _dataclass_from_dict(cls, d, overrides=overrides)

    def mapping_revisit_allowed_shift_m(self, score: float) -> float:
        """Max XY shift a mapping revisit may apply for this match score.

        Below ``mapping_revisit_min_score`` the hard base cap applies. Above it
        the allowed shift grows linearly toward
        ``max_shift_m + max_shift_soft_m`` so a strong rejoin a bit past the
        base (the 10.5 m / 10.0 m miss that left a doubled corridor) is kept.
        """
        base = float(self.mapping_revisit_max_shift_m)
        soft = float(self.mapping_revisit_max_shift_soft_m)
        if soft <= 0.0 or not math.isfinite(score):
            return base
        min_s = float(self.mapping_revisit_min_score)
        if score <= min_s:
            return base
        t = min(1.0, (float(score) - min_s) / max(1e-6, 1.0 - min_s))
        return base + soft * t

    def required_dependencies(self) -> List[str]:
        if self.sim.enabled:
            # Lidars / movement sensors are in-process SimSensors; only Base
            # (typically viam-labs:nav-stack:sim-base) is a Viam dependency.
            return [self.base]
        deps = [self.base, *[lidar.name for lidar in self.lidars]]
        if self.movement_sensor:
            deps.append(self.movement_sensor)
        if self.heading_sensor:
            deps.append(self.heading_sensor)
        if self.lean_sensor and self.lean_sensor not in deps:
            deps.append(self.lean_sensor)
        return deps

    def uses_sim(self) -> bool:
        return bool(self.sim.enabled)

    def recordings_dir(self) -> str:
        """Where recordings go: ``record_dir``, else ``recordings`` beside ``maps_dir``."""
        if self.record_dir:
            return self.record_dir
        import os

        maps = os.path.normpath(os.path.expanduser(self.maps_dir))
        return os.path.join(os.path.dirname(maps), "recordings")

    def slam_lidars(self) -> List[LidarConfig]:
        """Lidars used for SLAM matching/mapping (excludes ``obstacles_only``)."""
        return [lidar for lidar in self.lidars if not lidar.obstacles_only]

    def vision_lidar_configs(self) -> List[LidarConfig]:
        """``lidars[]`` entries selected as RGB-D vision cameras."""
        if not self.vision_enabled or not self.vision_cameras:
            return []
        by_name = {lidar.name: lidar for lidar in self.lidars}
        out: List[LidarConfig] = []
        for name in self.vision_cameras:
            lidar = by_name.get(name)
            if lidar is not None:
                out.append(lidar)
        return out

    def uses_builtin_slam(self) -> bool:
        return self.slam_backend == SLAM_BACKEND_BUILTIN

    def tick_rate_hz(self) -> float:
        """Builtin SLAM predict/update loop rate (Hz)."""
        return max(float(self.scan_rate_hz), float(self.odom_rate_hz))


@dataclass
class NavConfig:
    slam_service: str
    base: str
    kinematics: str = DIFFERENTIAL
    # Car-like bases only: tightest turn the base can drive (metres, measured
    # at the base origin). Set a little above the mechanical minimum so the
    # driver never saturates its steering. None for differential / omni.
    min_turning_radius_m: Optional[float] = None
    robot_radius: float = 0.22  # meters
    # Rectangular footprint (metres, optional). A single ``robot_radius`` has to
    # cover both driving and spinning, so it must be the half-diagonal — which
    # seals every gap narrower than 2·radius even when the robot easily fits
    # (0.59 m robot refusing an 0.84 m doorway). Given length+width, clearance
    # uses the half-width and rotation uses the half-diagonal instead.
    footprint_length_m: Optional[float] = None
    footprint_width_m: Optional[float] = None
    # Hard buffer past the body, on each side (metres). Used as the inscribed
    # radius for *both* the global planner costmap and the local costmap:
    # ``inscribed_radius_m() + clearance_m``. Soft inflation (if any) starts
    # outside this. ``0`` keeps today's body-only hard disk.
    clearance_m: float = 0.2
    # Forward/backward speed cap (m/s), along the base's forward axis — Viam
    # ``linear.y`` on a Y-forward base. Legacy key: ``max_vel_x``.
    max_linear_velocity: float = 0.6
    # Sideways speed cap (m/s) for a ``crab`` or ``omni`` base. Unset, it is
    # half of ``max_linear_velocity``. A ``differential`` base never slides.
    max_vel_y: float = 0.0
    # A ``crab`` or ``omni`` base slides, holding its heading, through the
    # last ``slide_max_m`` of a path instead of turning toward it: a goal
    # beside or just behind the robot is reached without turning twice, and
    # a goal pose is parked on precisely. 0 turns sliding off.
    slide_max_m: float = 1.0
    max_vel_theta: float = 1.5  # rad/s
    # A certified safety sensor covers an arc of travel directions this wide
    # (degrees), centered ``safety_arc_center_deg`` from straight ahead
    # (positive to the left). Any point of the body, arms included, that moves
    # in a direction outside the arc is held to
    # ``safety_arc_outside_max_velocity`` (m/s): reversing, sliding sideways
    # and the corners' swing in a turn (``nav/motion/safety_arc``). Unset, there
    # is no such limit; ``0`` means no direction is covered.
    safety_arc_deg: Optional[float] = None
    safety_arc_center_deg: float = 0.0
    safety_arc_outside_max_velocity: float = 0.3
    acc_lim_x: float = 1.0
    acc_lim_theta: float = 2.0
    # Soft-inflation band width *past* the hard clearance (additive).
    inflation_margin_m: Optional[float] = None
    # Stop the base when the control loop has sent nothing for this long while
    # the robot moves (seconds; 0 turns it off). Viam bases keep the last
    # command, so a stalled tick otherwise leaves the robot driving blind.
    # 1.0 s, not 0.5: on G2-Genie, whose SLAM shares the process, nav's loop
    # goes up to 0.67 s between commands in ordinary driving.
    cmd_vel_timeout: float = 1.0
    # Builtin nav control rate (Hz). Local costmap refreshes separately via
    # ``builtin.local_costmap_rate_hz`` (default 10) so follower ticks stay cheap.
    control_rate_hz: float = 10.0
    # Background refresh rate for ``obstacles_only`` depth cams (Hz). Nav never
    # awaits GetPointCloud on the control tick — this only throttles the
    # fire-and-forget refresh. Default 5 Hz (~0.2 s) keeps ankle-height depth
    # obstacles fresher on the gRPC path; prefer POSIX shm for 10–20 Hz.
    obstacles_only_rate_hz: float = 5.0
    # Remember depth returns and refuse to drive under them after they rise
    # out of the camera's vertical view. On by default the band is whatever
    # the depth camera already reports, up to its ``z_max``. Set
    # ``cart_height_m`` to ignore returns at or below the top of the cart.
    avoid_obstacles_above_cart: bool = True
    cart_height_m: Optional[float] = None
    # Reactive obstacle avoidance for simple go_to_* motion.
    simple_avoid_obstacles: bool = True
    simple_stop_distance: float = 0.4  # meters: stop forward + turn away inside this
    simple_slow_distance: float = 1.0  # meters: scale speed down inside this
    # Max scan age (s) still trusted for avoidance. Larger tolerates slower MiR
    # lidar reads; too small makes avoidance fail closed (no drive).
    simple_scan_max_age: float = 2.0
    # Optional stiction floors (m/s and rad/s) for simple go_to_* motion only.
    min_cmd_vel_x: float = 0.0
    min_cmd_vel_theta: float = 0.0
    # Builtin navigator only.
    nav_backend: str = NAV_BACKEND_BUILTIN
    builtin: BuiltinNavConfig = field(default_factory=BuiltinNavConfig)

    @classmethod
    def from_dict(cls, d: Mapping) -> "NavConfig":
        kinematics = d.get("kinematics", DIFFERENTIAL)
        if kinematics not in KINEMATICS:
            raise ValueError(f"kinematics must be one of {sorted(KINEMATICS)}")
        min_turn = _optional_positive(d.get("min_turning_radius_m"))
        if kinematics == ACKERMANN and min_turn is None:
            raise ValueError(
                "kinematics 'ackermann' needs min_turning_radius_m > 0, got "
                f"{d.get('min_turning_radius_m')!r}"
            )
        backend = str(d.get("nav_backend", NAV_BACKEND_BUILTIN) or NAV_BACKEND_BUILTIN)
        if backend not in NAV_BACKENDS:
            raise ValueError(
                f"nav_backend must be {NAV_BACKEND_BUILTIN!r}, got {backend!r}"
            )
        defs = _config_field_defaults(cls)
        footprint = resolve_footprint(d)
        overrides: Dict[str, Any] = {
            "slam_service": d["slam_service"],
            "base": d["base"],
            "kinematics": kinematics,
            "min_turning_radius_m": min_turn if kinematics == ACKERMANN else None,
            "footprint_length_m": footprint.length_m,
            "footprint_width_m": footprint.width_m,
            "robot_radius": footprint_robot_radius(footprint, defs["robot_radius"]),
            "inflation_margin_m": _optional_positive(d.get("inflation_margin_m")),
            "nav_backend": backend,
            # Top-level goal tolerances fill in when the nested block omits them
            # (nested wins on conflict).
            "builtin": BuiltinNavConfig.from_dict(_merge_top_level_nav_tuning(d)),
            "max_linear_velocity": float(
                d["max_linear_velocity"]
                if "max_linear_velocity" in d
                else d.get("max_vel_x", defs["max_linear_velocity"])
            ),
            # Legacy aliases: simple_min_vel_x / simple_min_vel_theta.
            "min_cmd_vel_x": float(
                d["min_cmd_vel_x"]
                if "min_cmd_vel_x" in d
                else d.get("simple_min_vel_x", defs["min_cmd_vel_x"])
            ),
            "min_cmd_vel_theta": float(
                d["min_cmd_vel_theta"]
                if "min_cmd_vel_theta" in d
                else d.get("simple_min_vel_theta", defs["min_cmd_vel_theta"])
            ),
        }
        if "control_rate_hz" in d:
            overrides["control_rate_hz"] = _positive_hz(
                d["control_rate_hz"], "control_rate_hz"
            )
        if "obstacles_only_rate_hz" in d:
            overrides["obstacles_only_rate_hz"] = _positive_hz(
                d["obstacles_only_rate_hz"], "obstacles_only_rate_hz"
            )
        if "cart_height_m" in d:
            height = _optional_positive(d.get("cart_height_m"))
            if d.get("cart_height_m") not in (None, 0, 0.0) and height is None:
                raise ValueError(
                    f"cart_height_m must be > 0, got {d.get('cart_height_m')!r}"
                )
            overrides["cart_height_m"] = height
        if "avoid_obstacles_above_cart" in d:
            overrides["avoid_obstacles_above_cart"] = bool(
                d["avoid_obstacles_above_cart"]
            )
        if "clearance_m" in d:
            clearance = float(d["clearance_m"])
            if clearance < 0.0:
                raise ValueError(f"clearance_m must be >= 0, got {clearance}")
            overrides["clearance_m"] = clearance
        if "inflation_radius" in d:
            raise ValueError(
                "inflation_radius is removed; use clearance_m (hard buffer past "
                "the body) and inflation_margin_m (optional soft band past that)"
            )
        for key in ("max_vel_y", "slide_max_m"):
            if key in d:
                value = float(d[key])
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"{key} must be >= 0, got {d[key]!r}")
                overrides[key] = value
        if kinematics in SIDEWAYS_KINEMATICS and overrides.get("max_vel_y", 0.0) <= 0.0:
            overrides["max_vel_y"] = 0.5 * float(overrides["max_linear_velocity"])
        if "cmd_vel_timeout" in d:
            timeout = float(d["cmd_vel_timeout"])
            if not math.isfinite(timeout) or timeout < 0.0:
                raise ValueError(
                    f"cmd_vel_timeout must be >= 0 seconds (0 turns it off), "
                    f"got {d['cmd_vel_timeout']!r}"
                )
            overrides["cmd_vel_timeout"] = timeout
        overrides.update(_safety_arc_overrides(d))
        return _dataclass_from_dict(cls, d, overrides=overrides)

    def moves_sideways(self) -> bool:
        """Whether nav may command this base sideways (``crab`` or ``omni``)."""
        return self.kinematics in SIDEWAYS_KINEMATICS and self.max_vel_y > 0.0

    def safety_arc(self):
        """The safety sensor's arc and the limit outside it; None when not set."""
        if self.safety_arc_deg is None:
            return None
        from .nav.motion.safety_arc import SafetyArc

        return SafetyArc(
            width_deg=float(self.safety_arc_deg),
            center_deg=float(self.safety_arc_center_deg),
            outside_max_mps=float(self.safety_arc_outside_max_velocity),
        )

    def inscribed_radius_m(self) -> float:
        """Body half-width (or ``robot_radius``): the physical driving radius."""
        if self.footprint_width_m:
            return max(0.01, float(self.footprint_width_m) / 2.0)
        return float(self.robot_radius)

    def hard_clearance_radius_m(self) -> float:
        """Hard (inscribed) radius for global and local costmaps.

        Body plus ``clearance_m`` on each side. Soft inflation, if configured,
        starts outside this disk.
        """
        return self.inscribed_radius_m() + max(0.0, float(self.clearance_m))

    def circumscribed_radius_m(self) -> float:
        """Clearance radius for *rotating*: what the body sweeps turning in place."""
        if self.footprint_width_m and self.footprint_length_m:
            return math.hypot(
                float(self.footprint_length_m) / 2.0,
                float(self.footprint_width_m) / 2.0,
            )
        return max(float(self.robot_radius), self.inscribed_radius_m())

    def nose_offset_m(self) -> float:
        """Distance from the body centre to the bumper (forward stop distance)."""
        if self.footprint_length_m:
            return max(0.01, float(self.footprint_length_m) / 2.0)
        return float(self.robot_radius)

    def wheel_half_track_m(self) -> float:
        """Half the drive track, for the skid-steer arc envelope."""
        if self.footprint_width_m:
            return max(0.08, 0.9 * float(self.footprint_width_m) / 2.0)
        return max(0.08, 0.6 * float(self.robot_radius))

    def effective_inflation_radius_m(self) -> float:
        """Absolute soft-inflation outer radius the costmap should use."""
        hard = self.hard_clearance_radius_m()
        if self.inflation_margin_m is not None:
            return hard + float(self.inflation_margin_m)
        return hard

    def inflation_is_noop(self) -> bool:
        """True when there is no soft band past hard clearance."""
        return (
            self.effective_inflation_radius_m() <= self.hard_clearance_radius_m() + 1e-6
        )

    def effective_local_inflation_radius_m(self) -> float:
        """Absolute soft outer radius for *live* (scan) hits in the local costmap.

        Hard disk is always ``hard_clearance_radius_m()``. Extra soft on live
        hits only if ``local_inflation_margin_m`` is set.
        """
        hard = self.hard_clearance_radius_m()
        margin = self.builtin.local_inflation_margin_m
        if margin is not None:
            return hard + float(margin)
        return hard

    def control_period_s(self) -> float:
        """Seconds between builtin nav control ticks."""
        return 1.0 / float(self.control_rate_hz)

    def obstacles_only_period_s(self) -> float:
        """Seconds between background ``obstacles_only`` depth refreshes."""
        return 1.0 / float(self.obstacles_only_rate_hz)

    def uses_builtin_nav(self) -> bool:
        return True

    def required_dependencies(self) -> List[str]:
        return [self.slam_service, self.base]


@dataclass
class ExternalNavConfig:
    """Config for ``viam-labs:nav-stack:navigation-external``.

    Drives builtin navigation from an arbitrary Viam ``rdk:service:slam``.
    One flat attributes block yields both a sensor ``SlamConfig`` (base, lidars,
    movement sensor, odom tuning) and a ``NavConfig``; ``slam_service`` names the
    SLAM dependency.
    """

    slam_service: str
    bridge: SlamConfig
    nav: NavConfig
    # Trust the movement sensor's Position as an absolute odom pose. Off by
    # default: dead-reckoned IMU Position drifts (see odom_source.py).
    trust_movement_sensor_pose: bool = False
    # Snap yaw from the movement sensor's Orientation instead of integrating gyro.
    snap_heading: bool = False

    @classmethod
    def from_dict(cls, d: Mapping) -> "ExternalNavConfig":
        return cls(
            slam_service=d["slam_service"],
            bridge=SlamConfig.from_dict(d),
            nav=NavConfig.from_dict(d),
            trust_movement_sensor_pose=bool(d.get("trust_movement_sensor_pose", False)),
            snap_heading=bool(d.get("snap_heading", False)),
        )

    def required_dependencies(self) -> List[str]:
        # Union of nav deps (slam_service, base) and sensor deps (base, lidars,
        # movement/heading sensors), de-duplicated preserving order.
        deps = [*self.nav.required_dependencies(), *self.bridge.required_dependencies()]
        return list(dict.fromkeys(deps))


@dataclass
class NavCameraConfig:
    """Config for ``viam-labs:nav-stack:nav-camera``.

    A visualization camera that renders the running navigation service's
    global costmap with the active plan(s), robot pose, footprint and goal
    overlaid. ``navigation`` names the ``navigation`` / ``navigation-external``
    service whose in-process viz store supplies the data.
    """

    navigation: str
    max_dim: int = 700
    plan_history_len: int = 8
    robot_radius_m: float = 0.22
    show_global_plan: bool = True
    show_local_plan: bool = True
    show_pose: bool = True
    show_footprint: bool = True
    show_goal: bool = True
    show_history: bool = True
    # Windowing: "full" (whole map), "follow" (window_size_m square tracking the
    # robot), or "region" (fixed map-frame bbox from window_{min,max}_{x,y}).
    window_mode: str = "full"
    window_size_m: float = 6.0
    window_min_x: Optional[float] = None
    window_min_y: Optional[float] = None
    window_max_x: Optional[float] = None
    window_max_y: Optional[float] = None

    @classmethod
    def from_dict(cls, d: Mapping) -> "NavCameraConfig":
        def _optf(key: str) -> Optional[float]:
            v = d.get(key)
            return None if v is None else float(v)

        return cls(
            navigation=d["navigation"],
            max_dim=int(d.get("max_dim", 700)),
            plan_history_len=int(d.get("plan_history_len", 8)),
            robot_radius_m=float(d.get("robot_radius_m", 0.22)),
            show_global_plan=bool(d.get("show_global_plan", True)),
            show_local_plan=bool(d.get("show_local_plan", True)),
            show_pose=bool(d.get("show_pose", True)),
            show_footprint=bool(d.get("show_footprint", True)),
            show_goal=bool(d.get("show_goal", True)),
            show_history=bool(d.get("show_history", True)),
            window_mode=str(d.get("window_mode", "full")).lower(),
            window_size_m=float(d.get("window_size_m", 6.0)),
            window_min_x=_optf("window_min_x"),
            window_min_y=_optf("window_min_y"),
            window_max_x=_optf("window_max_x"),
            window_max_y=_optf("window_max_y"),
        )

    def required_dependencies(self) -> List[str]:
        # Depend on the navigation service so Viam constructs it (and registers
        # its viz store) before this camera.
        return [self.navigation]


@dataclass
class ExploreConfig:
    """Config for ``viam-labs:nav-stack:explore``.

    Autonomous mapping drive: sends the navigation service to frontiers of the
    live SLAM grid until none are reachable (or ``start``'s optional
    ``duration_s`` runs out), then saves the map and returns home.
    """

    slam_service: str
    navigation_service: str
    base: str
    max_linear_mps: float = 0.4
    home_tolerance_m: float = 0.5
    # Frontiers shorter than this are ignored (map speckle, gaps under furniture).
    min_frontier_m: float = 0.5

    @classmethod
    def from_dict(cls, d: Mapping) -> "ExploreConfig":
        names = {}
        for key in ("slam_service", "navigation_service", "base"):
            value = d.get(key)
            if not value:
                raise ValueError(f"explore config requires {key!r}")
            names[key] = str(value)
        return cls(
            **names,
            max_linear_mps=float(d.get("max_linear_mps", 0.4)),
            home_tolerance_m=float(d.get("home_tolerance_m", 0.5)),
            min_frontier_m=float(d.get("min_frontier_m", 0.5)),
        )

    def required_dependencies(self) -> List[str]:
        return [self.slam_service, self.navigation_service, self.base]


@dataclass
class ExploreViewConfig:
    """Config for ``viam-labs:nav-stack:explore-view``.

    Wraps the ``nav-camera`` render and stamps an exploration-status HUD on top
    (phase, elapsed/remaining, map coverage, keyframe count, leg counters).
    Reads the nav viz bridge keyed by ``navigation`` and queries the explore
    service named by ``explore`` via ``do_command({"command": "status"})``.
    """

    navigation: str
    explore: str
    max_dim: int = 700
    plan_history_len: int = 8
    robot_radius_m: float = 0.22
    show_global_plan: bool = True
    show_local_plan: bool = True
    show_pose: bool = True
    show_footprint: bool = True
    show_goal: bool = True
    show_history: bool = True
    window_mode: str = "full"
    window_size_m: float = 6.0
    window_min_x: Optional[float] = None
    window_min_y: Optional[float] = None
    window_max_x: Optional[float] = None
    window_max_y: Optional[float] = None
    # Max wait on the explore status DoCommand before falling back to a
    # stats-less render. Keeps the camera stream snappy if explore is wedged.
    status_timeout_s: float = 0.5

    @classmethod
    def from_dict(cls, d: Mapping) -> "ExploreViewConfig":
        def _optf(k: str) -> Optional[float]:
            v = d.get(k)
            return None if v is None else float(v)

        navigation = d.get("navigation")
        explore = d.get("explore")
        if not navigation:
            raise ValueError("explore-view config requires 'navigation'")
        if not explore:
            raise ValueError("explore-view config requires 'explore'")
        return cls(
            navigation=str(navigation),
            explore=str(explore),
            max_dim=int(d.get("max_dim", 700)),
            plan_history_len=int(d.get("plan_history_len", 8)),
            robot_radius_m=float(d.get("robot_radius_m", 0.22)),
            show_global_plan=bool(d.get("show_global_plan", True)),
            show_local_plan=bool(d.get("show_local_plan", True)),
            show_pose=bool(d.get("show_pose", True)),
            show_footprint=bool(d.get("show_footprint", True)),
            show_goal=bool(d.get("show_goal", True)),
            show_history=bool(d.get("show_history", True)),
            window_mode=str(d.get("window_mode", "full")).lower(),
            window_size_m=float(d.get("window_size_m", 6.0)),
            window_min_x=_optf("window_min_x"),
            window_min_y=_optf("window_min_y"),
            window_max_x=_optf("window_max_x"),
            window_max_y=_optf("window_max_y"),
            status_timeout_s=float(d.get("status_timeout_s", 0.5)),
        )

    def required_dependencies(self) -> List[str]:
        # The navigation service supplies the viz bridge; the explore service
        # supplies the status DoCommand. Both must be constructed first.
        return [self.navigation, self.explore]
