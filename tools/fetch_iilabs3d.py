"""Lay out IILABS 3D runs the way the LILocBench harness reads them, with the 3D lidar's clouds.

    pip install iilabs3d-toolkit rosbags
    iilabs3d download ~/datasets/iilabs3d bench livox_mid_360     # bags + ground truth
    python tools/fetch_iilabs3d.py                                # convert, draw the map

IILABS 3D (Ribeiro et al., "Indoor Benchmark of 3-D LiDAR SLAM at iilab",
IEEE Access 2025; https://jorgedfr.github.io/3d_lidar_slam_benchmark_at_iilab/)
records a wheeled robot (mecanum drive) indoors with one 3D lidar per run (a
Livox Mid-360, Ouster OS1-64, RoboSense Helios or Velodyne VLP-16), a Hokuyo
2D lidar, an Xsens IMU and wheel odometry, with motion-capture ground truth in
one room, "Nav A". Its license is CC BY-SA 4.0. Everything this writes stays
under ``--data``, outside this repository.

The published ground truth (``ground_truth.tum``) starts every run at the
origin. Each sequence's ``raw_data.bag`` (next to it on the server, saved here
as ``raw_gt.bag``) holds the same poses in the motion-capture room's frame, so
every run is converted into that one frame: a map drawn in one run fits the
others. The published rows are exactly the raw poses relative to the first.

Per run it writes ``<data>/<run>/`` as LILocBench lays out a run:

- ``laser_scan_front/ranges.txt``, ``laser_specs.yaml``: the Hokuyo
- ``dingo_velocity_controller/odom.txt``: wheel odometry in LILocBench's columns
- ``imu_tilt.txt``: the robot's IMU roll and pitch (stamp, radians), for ramps
- ``gt_poses.txt``: motion capture (TUM rows, base_link, room frame), less
  the poses the driver repeated while the robot was out of the room
- ``transformations.yaml``: base to Hokuyo, base to 3D lidar; placeholder
  camera frames (there is no camera, and no images are written)
- ``lidar3d/``: every 3D cloud in the lidar's frame, ``points.npy``
  (float32, x y z), ``offsets.npy`` (frame i is ``offsets[i]:offsets[i+1]``),
  ``stamps.npy``, and ``spec.yaml`` (the sensor). Points past 25 m or more
  than 0.3 m below or 3 m above base_link are dropped; nothing else is.

and ``<data>/map_office/``: an occupancy map drawn from ``--map-from``'s
Hokuyo scans at their ground-truth poses, the map the other runs localize in.
A second root, ``<data>_lidar3d_map/``, links to the same runs with a map
drawn from ``--map-from``'s 3D clouds instead, for localizing with the 3D
lidar (``--data <data>_lidar3d_map --lidars lidar3d``).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.fetch_openloris import (  # noqa: E402
    START_EVERY_S,
    START_LEAVES_S,
    _stamp,
    _tf_entry,
    _tf_matrix,
    _write_ranges,
    draw_map,
)

DEFAULT_RAW = Path.home() / "datasets" / "iilabs3d" / "iilabs3d_dataset" / "benchmark"
DEFAULT_DATA = Path.home() / "datasets" / "iilabs3d" / "livox_mid_360"
SENSOR_DIR = {"livox_mid_360": "livox_mid-360"}
RUNS = ("nav_a_diff", "nav_a_omni", "loop", "slippage", "ramp", "elevator")
NS = "eve/"
# The 3D clouds kept: within this range of the lidar, and between these
# heights in base_link (the floor is at -0.0508 m).
CLOUD_RANGE_M = 25.0
CLOUD_Z_BASE_M = (-0.3, 3.0)
# A placeholder camera: LilocSequence reads a camera's frames and intrinsics.
_PLACEHOLDER_K = {
    "height": 480,
    "width": 640,
    "distortion_model": "plumb_bob",
    "distortion_coefficients": [0.0] * 5,
    "K": [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0],
    "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    "P": [500.0, 0.0, 320.0, 0.0, 0.0, 500.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0],
}


def _strip(frame: str) -> str:
    return frame[len(NS) :] if frame.startswith(NS) else frame


def _cloud_xyz(msg) -> np.ndarray:
    """``(N, 3)`` float32 x y z of a PointCloud2 whose fields start x, y, z as float32."""
    names = [f.name for f in msg.fields][:3]
    if names != ["x", "y", "z"] or any(f.datatype != 7 for f in msg.fields[:3]):
        raise ValueError(f"unexpected cloud fields: {[f.name for f in msg.fields]}")
    n = int(msg.width) * int(msg.height)
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(n, int(msg.point_step))
    return raw[:, :12].copy().view(np.float32).reshape(n, 3)


def _read_tilt(bag: Path) -> np.ndarray:
    """``(N, 3)`` stamp, roll, pitch (rad) from the robot's IMU, which sits square to base_link."""
    from rosbags.highlevel import AnyReader

    rows: List[List[float]] = []
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic == "/eve/imu/data"]
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            q = msg.orientation
            roll = math.atan2(
                2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y)
            )
            pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
            rows.append([_stamp(msg.header), roll, pitch])
    return np.array(sorted(rows)).reshape(-1, 3)


def _run_bag(folder: Path) -> Path:
    return next(p for p in sorted(folder.glob("*.bag")) if p.name != "raw_gt.bag")


def _read_gt(raw_bag: Path) -> np.ndarray:
    from rosbags.highlevel import AnyReader

    rows: List[List[float]] = []
    with AnyReader([raw_bag]) as reader:
        conns = [c for c in reader.connections if c.topic.endswith("/pose")]
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            p, q = msg.pose.position, msg.pose.orientation
            rows.append([_stamp(msg.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    if not rows:
        raise RuntimeError(f"{raw_bag}: no motion-capture poses")
    gt = np.array(sorted(rows))
    # Outside the motion-capture room the driver keeps publishing the last
    # pose it tracked, at full rate, until it sees the robot again (Loop: about
    # 50 s per lap, then an 18 m jump; Elevator: most of the run). A real
    # measurement never repeats to the last bit, so every row that repeats the
    # one before it is dropped: those stretches become gaps, which the harness
    # does not score.
    held = np.r_[False, np.all(gt[1:, 1:] == gt[:-1, 1:], axis=1)]
    return gt[~held]


def convert(bag: Path, raw_gt: Path, out: Path) -> dict:
    """One run's bag into LILocBench's layout under ``out``. Returns a short summary."""
    from rosbags.highlevel import AnyReader

    out.mkdir(parents=True, exist_ok=True)
    scans: List[Tuple[float, np.ndarray]] = []
    spec: Optional[dict] = None
    odom_rows: List[List[float]] = []
    tf: Dict[Tuple[str, str], np.ndarray] = {}
    cloud_stamps: List[float] = []
    cloud_parts: List[np.ndarray] = []
    cloud_frame = None
    base_from_lidar: Optional[np.ndarray] = None
    pending: List[Tuple[float, np.ndarray]] = []
    topics = {f"/{NS}scan", f"/{NS}odom", f"/{NS}lidar3d", "/tf_static"}
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            topic = conn.topic
            if topic == f"/{NS}scan":
                if spec is None:
                    spec = {
                        "angle_min": float(msg.angle_min),
                        "angle_max": float(msg.angle_max),
                        "angle_increment": float(msg.angle_increment),
                        "time_increment": float(msg.time_increment),
                        "scan_time": float(msg.scan_time),
                        "range_min": float(msg.range_min),
                        "range_max": float(msg.range_max),
                    }
                scans.append(
                    (_stamp(msg.header), np.asarray(msg.ranges, dtype=np.float32))
                )
            elif topic == f"/{NS}odom":
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                lin, ang = msg.twist.twist.linear, msg.twist.twist.angular
                odom_rows.append(
                    [_stamp(msg.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                    + [float(v) for v in msg.pose.covariance]
                    + [lin.x, lin.y, lin.z, ang.x, ang.y, ang.z]
                    + [float(v) for v in msg.twist.covariance]
                )
            elif topic == "/tf_static":
                for tr in msg.transforms:
                    key = (_strip(tr.header.frame_id), _strip(tr.child_frame_id))
                    tf[key] = _tf_matrix(
                        tr.transform.translation, tr.transform.rotation
                    )
            elif topic == f"/{NS}lidar3d":
                cloud_frame = _strip(msg.header.frame_id)
                pending.append((_stamp(msg.header), _cloud_xyz(msg)))
                if base_from_lidar is None and ("base_link", cloud_frame) in tf:
                    base_from_lidar = tf[("base_link", cloud_frame)]
                if base_from_lidar is not None:
                    for stamp, pts in pending:
                        cloud_stamps.append(stamp)
                        cloud_parts.append(_crop(pts, base_from_lidar))
                    pending = []
    if spec is None or not odom_rows or base_from_lidar is None:
        raise RuntimeError(
            f"{bag.name}: missing the Hokuyo, odometry or the 3D lidar's mount"
        )
    gt = _read_gt(raw_gt)

    lidar = out / "laser_scan_front"
    lidar.mkdir(exist_ok=True)
    (lidar / "laser_specs.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    _write_ranges(
        lidar / "ranges.txt",
        np.array([s for s, _r in scans]),
        np.stack([r for _s, r in scans]),
    )
    odom_dir = out / "dingo_velocity_controller"
    odom_dir.mkdir(exist_ok=True)
    np.savetxt(odom_dir / "odom.txt", np.array(odom_rows), fmt="%.9f")
    np.savetxt(out / "gt_poses.txt", gt, fmt="%.9f")
    np.savetxt(out / "imu_tilt.txt", _read_tilt(bag), fmt="%.9f %.6f %.6f")

    cloud_dir = out / "lidar3d"
    cloud_dir.mkdir(exist_ok=True)
    sizes = np.array([len(p) for p in cloud_parts], dtype=np.int64)
    np.save(cloud_dir / "points.npy", np.concatenate(cloud_parts).astype(np.float32))
    np.save(cloud_dir / "offsets.npy", np.concatenate([[0], np.cumsum(sizes)]))
    np.save(cloud_dir / "stamps.npy", np.array(cloud_stamps, dtype=np.float64))
    (cloud_dir / "spec.yaml").write_text(
        yaml.safe_dump(
            {
                "frame": "lidar3d_link",
                "kept_range_m": CLOUD_RANGE_M,
                "kept_z_base_link_m": list(CLOUD_Z_BASE_M),
                "floor_z_base_link_m": float(
                    -tf[("base_footprint", "base_link")][2, 3]
                ),
            },
            sort_keys=False,
        )
    )

    entries = [
        _tf_entry("base_link", "scan_front_link", tf[("base_link", "laser")]),
        _tf_entry("base_link", "lidar3d_link", base_from_lidar),
        _tf_entry("base_link", "camera_front_link", np.eye(4)),
        _tf_entry("camera_front_link", "camera_front_color_frame", np.eye(4)),
        _tf_entry("camera_front_link", "camera_front_depth_frame", np.eye(4)),
        _tf_entry(
            "camera_front_color_frame", "camera_front_color_optical_frame", np.eye(4)
        ),
        _tf_entry(
            "camera_front_depth_frame", "camera_front_depth_optical_frame", np.eye(4)
        ),
    ]
    (out / "transformations.yaml").write_text(yaml.safe_dump(entries, sort_keys=False))
    for kind in ("color", "depth"):
        cam = out / "camera_front" / kind
        (cam / "images").mkdir(parents=True, exist_ok=True)
        (cam / "intrinsics.yaml").write_text(
            yaml.safe_dump(_PLACEHOLDER_K, sort_keys=False)
        )

    span = float(gt[-1, 0] - gt[0, 0])
    starts = [0.0]
    while starts[-1] + START_EVERY_S <= span - START_LEAVES_S:
        starts.append(starts[-1] + START_EVERY_S)
    (out / "challenge_starts.yaml").write_text(yaml.safe_dump({"starts_s": starts}))
    return {
        "scans": len(scans),
        "odom": len(odom_rows),
        "gt": len(gt),
        "clouds": len(cloud_parts),
        "points_per_cloud": int(np.median(sizes)) if len(sizes) else 0,
        "gt_seconds": round(span, 1),
    }


def _crop(pts: np.ndarray, base_from_lidar: np.ndarray) -> np.ndarray:
    """Points within ``CLOUD_RANGE_M`` and the kept height band, still in the lidar's frame."""
    ok = np.isfinite(pts).all(axis=1)
    pts = pts[ok]
    r = np.linalg.norm(pts, axis=1)
    z_base = pts @ base_from_lidar[2, :3] + base_from_lidar[2, 3]
    keep = (
        (r > 0.0)
        & (r <= CLOUD_RANGE_M)
        & (z_base >= CLOUD_Z_BASE_M[0])
        & (z_base <= CLOUD_Z_BASE_M[1])
    )
    return pts[keep]


def draw_map_lidar3d(data: Path, run: str, out_root: Path) -> Path:
    """A second data root, ``out_root``, whose map is drawn from ``run``'s 3D lidar.

    The map a 3D-lidar robot would localize in: each cloud flattened as the
    stack flattens it (tools/vision_eval/lilocbench.py, ``LIDAR3D``), placed
    at its ground-truth pose. ``out_root`` links to every run in ``data``, so
    the harness reads the same runs against this map (``--data out_root``).
    """
    from src.slam_builtin import occupancy as occ
    from tools.fetch_openloris import MAP_RESOLUTION
    from tools.vision_eval.lilocbench import LIDAR3D, LilocSequence

    out_root.mkdir(parents=True, exist_ok=True)
    for child in data.iterdir():
        link = out_root / child.name
        if (
            child.is_dir()
            and child.name not in ("map_office", "cache")
            and not link.exists()
        ):
            link.symlink_to(child.resolve())
    seq = LilocSequence(data, run)
    seq.lidars = (LIDAR3D,)
    grid = occ.empty_grid(resolution=MAP_RESOLUTION)
    for stamp in seq.scan_stamps():
        pose = seq.gt_pose(float(stamp))
        scan = seq.scan(float(stamp)) if pose is not None else None
        if scan is None:
            continue
        grid = occ.insert_scan(
            grid,
            pose.x,
            pose.y,
            pose.theta,
            np.asarray(scan.ranges, dtype=float),
            scan.angle_min,
            scan.angle_increment,
            range_min=scan.range_min,
            range_max=min(scan.range_max, 25.0),
            max_beams=len(scan.ranges),
        )
    return _write_map(grid, out_root, f"{run} ({LIDAR3D})")


def _write_map(grid, root: Path, drawn_from: str) -> Path:
    from PIL import Image

    from src.slam_builtin import occupancy as occ

    int16 = occ.to_occupancy_int16(grid)
    img = np.full(int16.shape, 205, dtype=np.uint8)
    img[int16 >= 50] = 0
    img[(int16 >= 0) & (int16 < 50)] = 254
    folder = root / "map_office"
    folder.mkdir(exist_ok=True)
    Image.fromarray(np.flipud(img)).save(folder / "map_office.png")
    res = float(grid.resolution)
    meta = {
        "image": "map_office.png",
        "resolution": res,
        # The centre of the first cell, as tools/fetch_openloris.py writes it.
        "origin": [float(grid.origin_x) + res / 2, float(grid.origin_y) + res / 2, 0.0],
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
        "negate": 0,
        "drawn_from": drawn_from,
    }
    (folder / "map_office.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--raw", type=Path, default=DEFAULT_RAW, help="the toolkit's benchmark folder"
    )
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--sensor", choices=sorted(SENSOR_DIR), default="livox_mid_360")
    ap.add_argument("--sequences", nargs="+", default=list(RUNS))
    ap.add_argument("--map-from", default="nav_a_diff")
    ap.add_argument("--no-convert", action="store_true", help="only redraw the map")
    ap.add_argument(
        "--gt-only", action="store_true", help="only rewrite each run's gt_poses.txt"
    )
    ap.add_argument(
        "--tilt-only", action="store_true", help="only write each run's imu_tilt.txt"
    )
    args = ap.parse_args(argv)
    raw = args.raw.expanduser() / SENSOR_DIR[args.sensor]
    data = args.data.expanduser()
    if args.tilt_only:
        for run in args.sequences:
            tilt = _read_tilt(_run_bag(raw / run))
            np.savetxt(data / run / "imu_tilt.txt", tilt, fmt="%.9f %.6f %.6f")
            print(f"{run}: {len(tilt)} IMU orientations")
        return 0
    if args.gt_only:
        for run in args.sequences:
            gt = _read_gt(raw / run / "raw_gt.bag")
            np.savetxt(data / run / "gt_poses.txt", gt, fmt="%.9f")
            print(f"{run}: {len(gt)} ground-truth poses kept")
        return 0
    if not args.no_convert:
        for run in args.sequences:
            folder = raw / run
            bags = sorted(p for p in folder.glob("*.bag") if p.name != "raw_gt.bag")
            raw_gt = folder / "raw_gt.bag"
            if len(bags) != 1 or not raw_gt.is_file():
                print(
                    f"{run}: skipped (need one sensor bag and raw_gt.bag in {folder})"
                )
                continue
            print(f"{run}: {convert(bags[0], raw_gt, data / run)}", flush=True)
    if (data / args.map_from).is_dir():
        print(f"map drawn from {args.map_from}: {draw_map(data, args.map_from)}")
        if (data / args.map_from / "lidar3d").is_dir():
            root = data.parent / f"{data.name}_lidar3d_map"
            print(f"3D lidar map: {draw_map_lidar3d(data, args.map_from, root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
