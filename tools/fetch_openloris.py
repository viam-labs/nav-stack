"""Fetch OpenLORIS-Scene and lay it out the way the LILocBench harness reads it.

    python tools/fetch_openloris.py                        # office scene into ~/datasets/openloris
    python tools/fetch_openloris.py --camera-hz 2          # more camera frames
    python tools/fetch_openloris.py --map-from office1-1   # the run the reference map is drawn from
    python tools/fetch_openloris.py --no-convert           # redraw the map, recheck scan stamps

Needs the ``rosbags`` package (``pip install rosbags``) to read the ROS bags.

OpenLORIS-Scene (Shi et al., "Are We Ready for Service Robots? The
OpenLORIS-Scene Datasets for Lifelong SLAM", ICRA 2020) records a wheeled
robot with a Hokuyo 2D lidar, wheel odometry and RealSense cameras in the
same places over several days. Its license is CC BY-ND 4.0: any use is
allowed, distributing derived datasets is not, so everything this writes
stays under ``--data``, outside this repository.

Only the office scene's ground truth comes from motion capture. In the other
scenes it was made by laser SLAM on the same Hokuyo scans, which makes them
unfit for judging a lidar localizer, so only the office scene is supported.

Per run it writes ``<data>/<run>/`` as LILocBench lays out a run, so every
experiment in tools/eval_vision.py reads it unchanged (``--data``):

- ``laser_scan_front/ranges.txt``, ``laser_specs.yaml``: ``/scan``
- ``dingo_velocity_controller/odom.txt``: ``/odom`` in LILocBench's columns
- ``gt_poses.txt``: ``/gt`` (TUM rows; already the robot base, which drives
  along its ground-truth heading)
- ``transformations.yaml``: base to lidar, base to colour camera
- ``camera_front/{color,depth}``: intrinsics and images at ``--camera-hz``
  (depth is the camera's depth aligned to colour)
- ``challenge_starts.yaml``: start times for the challenge protocol

and ``<data>/map_office/``: an occupancy map drawn from ``--map-from``'s scans
at their ground-truth poses, the map the other runs localize in.

Then each other run's scan stamps are checked against that map (see
``restamp_scans``): office1-6 and office1-7 were recorded with scan stamps
about 0.8 s early, and are corrected (``stamp_shift_s`` in
``laser_specs.yaml``) so every localizer reads scans taken when they say.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.slam_builtin import occupancy as occ  # noqa: E402

DEFAULT_DATA = Path.home() / "datasets" / "openloris"
HF = "https://huggingface.co/datasets/shixuesong/openloris-scene/resolve/main"
SCENES = {
    "office": ("rosbag/office1-1_7-rosbag.tar", [f"office1-{k}" for k in range(1, 8)])
}
MAP_RESOLUTION = 0.05
# The challenge protocol starts a run at several times with no pose; these
# runs are 12-53 s long, so one start every 15 s that leaves 15 s to go.
START_EVERY_S = 15.0
START_LEAVES_S = 15.0
# Scan clock check: shifts tried, the turn rate that makes a shift show, and
# the smallest measured shift that is corrected. Below it a shift is a delay
# any lidar may have, and the localizers must cope with it (LILocBench's front
# lidar runs 100 ms late; nav-stack's calibration learns up to 250 ms). The
# small shifts measured here also disagreed with a second measurement against
# each run's own still scans (office1-5: +0.15 s against the reference map,
# +0.025 s against its own), while office1-6 read +0.825 / +0.775 s.
SHIFTS_S = np.arange(-1.2, 1.2001, 0.025)
SHIFT_MIN_TURN_DEG_S = 12.0
SHIFT_MIN_SCANS = 10
SHIFT_MIN_S = 0.25


def _stamp(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_quat(r: np.ndarray) -> Tuple[float, float, float, float]:
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2.0
    x = math.copysign(
        math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2.0, r[2, 1] - r[1, 2]
    )
    y = math.copysign(
        math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2.0, r[0, 2] - r[2, 0]
    )
    z = math.copysign(
        math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2.0, r[1, 0] - r[0, 1]
    )
    return x, y, z, w


def _tf_matrix(translation, rotation) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = _quat_matrix((rotation.x, rotation.y, rotation.z, rotation.w))
    out[:3, 3] = (translation.x, translation.y, translation.z)
    return out


def _tf_entry(parent: str, child: str, mat: np.ndarray) -> dict:
    x, y, z, w = _matrix_quat(mat[:3, :3])
    t = mat[:3, 3]
    return {
        "parent": parent,
        "child": child,
        "translation": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
        "rotation": {"x": float(x), "y": float(y), "z": float(z), "w": float(w)},
    }


# A camera's optical frame (z forward, x right, y down) in its body frame
# (x forward, y left, z up).
BODY_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _intrinsics_yaml(info) -> dict:
    # ROS 1 bags name the matrices in capitals, ROS 2 in lower case.
    def field(name: str):
        return (
            getattr(info, name, None)
            if hasattr(info, name)
            else getattr(info, name.upper())
        )

    return {
        "height": int(info.height),
        "width": int(info.width),
        "distortion_model": str(info.distortion_model),
        "distortion_coefficients": [float(v) for v in field("d")],
        "K": [float(v) for v in field("k")],
        "R": [float(v) for v in field("r")],
        "P": [float(v) for v in field("p")],
    }


def download(data: Path, scene: str) -> List[Path]:
    """The scene's bags under ``<data>/raw/bags``, fetched and unpacked if missing."""
    tar_rel, runs = SCENES[scene]
    raw = data / "raw"
    bags = raw / "bags"
    want = [bags / f"{run}.bag" for run in runs]
    if all(p.is_file() for p in want):
        return want
    raw.mkdir(parents=True, exist_ok=True)
    tar_path = raw / Path(tar_rel).name
    if not tar_path.is_file():
        print(f"downloading {tar_rel} ...", flush=True)
        subprocess.run(
            ["curl", "-fL", "-C", "-", "-o", str(tar_path), f"{HF}/{tar_rel}"],
            check=True,
        )
    bags.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        members = [
            m for m in tar.getmembers() if m.isfile() and m.name.endswith(".bag")
        ]
        for m in members:
            # Bags only, by their base names: nothing from the archive lands
            # outside the bags folder, and its scripts are not unpacked.
            m.name = Path(m.name).name
            tar.extract(m, bags)
    return want


def _write_ranges(path: Path, stamps: np.ndarray, ranges: np.ndarray) -> None:
    with path.open("w") as fh:
        for stamp, row in zip(stamps, ranges):
            fh.write(f"{stamp:.9f} " + " ".join(f"{r:.8e}" for r in row) + "\n")


def convert(bag: Path, out: Path, *, camera_hz: float) -> dict:
    """One bag into LILocBench's layout under ``out``. Returns a short summary."""
    from rosbags.highlevel import AnyReader

    out.mkdir(parents=True, exist_ok=True)
    scans: List[Tuple[float, np.ndarray]] = []
    spec: Optional[dict] = None
    odom_rows: List[List[float]] = []
    gt_rows: List[List[float]] = []
    tf: Dict[Tuple[str, str], np.ndarray] = {}
    infos: Dict[str, object] = {}
    color_frames: List[Tuple[float, np.ndarray]] = []
    depth_frames: Dict[float, np.ndarray] = {}
    period = 1.0 / camera_hz if camera_hz > 0 else math.inf
    next_color = -math.inf
    last_depth: Optional[Tuple[float, np.ndarray]] = None
    topics = {
        "/scan",
        "/odom",
        "/gt",
        "/tf_static",
        "/d400/color/camera_info",
        "/d400/aligned_depth_to_color/camera_info",
        "/d400/color/image_raw",
        "/d400/aligned_depth_to_color/image_raw",
    }
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        for conn, _t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            topic = conn.topic
            if topic == "/scan":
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
            elif topic == "/odom":
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                lin, ang = msg.twist.twist.linear, msg.twist.twist.angular
                odom_rows.append(
                    [_stamp(msg.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                    + [float(v) for v in msg.pose.covariance]
                    + [lin.x, lin.y, lin.z, ang.x, ang.y, ang.z]
                    + [float(v) for v in msg.twist.covariance]
                )
            elif topic == "/gt":
                for tr in msg.transforms:
                    t, q = tr.transform.translation, tr.transform.rotation
                    gt_rows.append(
                        [_stamp(tr.header), t.x, t.y, t.z, q.x, q.y, q.z, q.w]
                    )
            elif topic == "/tf_static":
                for tr in msg.transforms:
                    tf[(tr.header.frame_id, tr.child_frame_id)] = _tf_matrix(
                        tr.transform.translation, tr.transform.rotation
                    )
            elif topic.endswith("camera_info"):
                infos[topic] = msg
            elif topic == "/d400/color/image_raw":
                stamp = _stamp(msg.header)
                if stamp >= next_color:
                    next_color = stamp + period
                    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                        msg.height, msg.width, -1
                    )
                    if msg.encoding.lower().startswith("bgr"):
                        img = img[:, :, ::-1]
                    color_frames.append((stamp, img[:, :, :3].copy()))
                    # Its depth may have come first.
                    if last_depth is not None and abs(last_depth[0] - stamp) < 0.02:
                        depth_frames[stamp] = last_depth[1]
            elif topic == "/d400/aligned_depth_to_color/image_raw":
                stamp = _stamp(msg.header)
                depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(
                    msg.height, msg.width
                )
                last_depth = (stamp, depth.copy())
                if (
                    color_frames
                    and color_frames[-1][0] not in depth_frames
                    and abs(color_frames[-1][0] - stamp) < 0.02
                ):
                    depth_frames[color_frames[-1][0]] = last_depth[1]

    if spec is None or not odom_rows or not gt_rows:
        raise RuntimeError(f"{bag.name}: missing /scan, /odom or /gt")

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
    gt = np.array(sorted(gt_rows))
    np.savetxt(out / "gt_poses.txt", gt, fmt="%.9f")

    base_from_optical = tf[("base_link", "d400_color")]
    entries = [
        _tf_entry("base_link", "scan_front_link", tf[("base_link", "laser")]),
        _tf_entry(
            "base_link",
            "camera_front_link",
            base_from_optical @ np.linalg.inv(BODY_FROM_OPTICAL),
        ),
        _tf_entry("camera_front_link", "camera_front_color_frame", np.eye(4)),
        # Depth is aligned to colour: the same frame.
        _tf_entry("camera_front_link", "camera_front_depth_frame", np.eye(4)),
        _tf_entry(
            "camera_front_color_frame",
            "camera_front_color_optical_frame",
            BODY_FROM_OPTICAL,
        ),
        _tf_entry(
            "camera_front_depth_frame",
            "camera_front_depth_optical_frame",
            BODY_FROM_OPTICAL,
        ),
    ]
    (out / "transformations.yaml").write_text(yaml.safe_dump(entries, sort_keys=False))

    for kind, topic in (
        ("color", "/d400/color/camera_info"),
        ("depth", "/d400/aligned_depth_to_color/camera_info"),
    ):
        cam = out / "camera_front" / kind
        (cam / "images").mkdir(parents=True, exist_ok=True)
        (cam / "intrinsics.yaml").write_text(
            yaml.safe_dump(_intrinsics_yaml(infos[topic]), sort_keys=False)
        )
    kept = 0
    for stamp, img in color_frames:
        depth = depth_frames.get(stamp)
        if depth is None:
            continue
        name = f"{stamp:.9f}.png"
        Image.fromarray(img).save(out / "camera_front" / "color" / "images" / name)
        Image.fromarray(depth).save(out / "camera_front" / "depth" / "images" / name)
        kept += 1

    span = float(gt[-1, 0] - gt[0, 0])
    starts = [0.0]
    while starts[-1] + START_EVERY_S <= span - START_LEAVES_S:
        starts.append(starts[-1] + START_EVERY_S)
    (out / "challenge_starts.yaml").write_text(yaml.safe_dump({"starts_s": starts}))
    return {
        "scans": len(scans),
        "odom": len(odom_rows),
        "gt": len(gt),
        "images": kept,
        "seconds": round(span, 1),
    }


def draw_map(data: Path, run: str) -> Path:
    """``<data>/map_office`` from ``run``'s scans at their ground-truth poses."""
    from tools.vision_eval.lilocbench import LilocSequence

    seq = LilocSequence(data, run)
    seq.lidars = ("front",)
    lidar = seq._load_lidars()[0]  # noqa: SLF001
    grid = occ.empty_grid(resolution=MAP_RESOLUTION)
    for i, stamp in enumerate(lidar.stamps):
        pose = seq.gt_pose(float(stamp))
        if pose is None:
            continue
        sp = lidar.sensor_pose
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        grid = occ.insert_scan(
            grid,
            pose.x + c * sp.x - s * sp.y,
            pose.y + s * sp.x + c * sp.y,
            pose.theta + sp.theta,
            lidar.ranges[i].astype(float),
            lidar.angle_min,
            lidar.angle_increment,
            range_min=lidar.range_min,
            range_max=min(lidar.range_max, 25.0),
            max_beams=lidar.ranges.shape[1],
        )
    int16 = occ.to_occupancy_int16(grid)
    img = np.full(int16.shape, 205, dtype=np.uint8)
    img[int16 >= 50] = 0
    img[(int16 >= 0) & (int16 < 50)] = 254
    folder = data / "map_office"
    folder.mkdir(exist_ok=True)
    Image.fromarray(np.flipud(img)).save(folder / "map_office.png")
    res = float(grid.resolution)
    # The harness reads ``origin`` as the centre of the first cell, as AMCL
    # and LILocBench's map do (tools/vision_eval/lilocbench.py).
    meta = {
        "image": "map_office.png",
        "resolution": res,
        "origin": [float(grid.origin_x) + res / 2, float(grid.origin_y) + res / 2, 0.0],
        "occupied_thresh": 0.65,
        "free_thresh": 0.196,
        "negate": 0,
        "drawn_from": run,
    }
    (folder / "map_office.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    return folder


def measure_scan_shift(
    ref, scans: Sequence[Tuple[float, object]], truth: Callable[[float], object]
) -> Tuple[Optional[float], int]:
    """How much later than its stamp each scan was taken: (seconds, scans judged).

    For every scan taken while turning, the shift of ground truth at which
    the scan sits best on ``ref``'s walls; the median over the run. A turn
    is where a clock error shows: at 30 deg/s, 0.1 s is 3 degrees. ``None``
    when the run turns too little to tell.
    """
    from src.slam_builtin import scan_match

    field = scan_match.wall_field(ref)
    best = []
    for stamp, scan in scans:
        a, b = truth(stamp), truth(stamp + 0.05)
        if a is None or b is None or scan is None:
            continue
        rate = abs(
            math.degrees(
                math.atan2(math.sin(b.theta - a.theta), math.cos(b.theta - a.theta))
            )
        )
        if rate / 0.05 < SHIFT_MIN_TURN_DEG_S:
            continue
        costs = []
        for dt in SHIFTS_S:
            pose = truth(stamp + float(dt))
            costs.append(
                scan_match.fine_cost(ref, field, scan, pose)[0]
                if pose is not None
                else math.inf
            )
        best.append(float(SHIFTS_S[int(np.argmin(costs))]))
    if len(best) < SHIFT_MIN_SCANS:
        return None, len(best)
    return float(np.median(best)), len(best)


def restamp_scans(data: Path, run: str) -> Optional[float]:
    """Correct ``run``'s scan stamps by the shift measured against the reference map.

    In office1-6 and office1-7 the recorded scan stamps are about 0.8 s
    early against odometry and ground truth (which agree within 20 ms in
    every run); a localizer fed them matches each turning scan at a pose a
    quarter turn back. The bags carry no other clock (their record times are
    the header stamps), so the shift is measured from the data. A shift past
    ``SHIFT_MIN_S`` is a clock fault, not a lidar's delay: the stamps in
    ``ranges.txt`` are moved by it and the total is kept in
    ``laser_specs.yaml`` as ``stamp_shift_s``. In office1-7 the shift also
    varies along the run (0.55-1.0 s from turn to turn), so the correction
    is the run's median. Returns the shift applied (None: none needed or
    measurable).
    """
    from tools.vision_eval.lilocbench import LilocSequence, load_reference_map

    seq = LilocSequence(data, run)
    seq.lidars = ("front",)
    seq.deskew = None
    lidar = seq._load_lidars()[0]  # noqa: SLF001
    scans = [(float(t), seq.scan(float(t))) for t in lidar.stamps[::4]]
    shift, _judged = measure_scan_shift(load_reference_map(data), scans, seq.gt_pose)
    if shift is None or abs(shift) < SHIFT_MIN_S:
        return None
    folder = data / run / "laser_scan_front"
    spec = yaml.safe_load((folder / "laser_specs.yaml").read_text())
    spec["stamp_shift_s"] = round(float(spec.get("stamp_shift_s", 0.0)) + shift, 4)
    raw = np.loadtxt(folder / "ranges.txt", dtype=np.float64)
    raw[:, 0] += shift
    _write_ranges(folder / "ranges.txt", raw[:, 0], raw[:, 1:])
    (folder / "laser_specs.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return shift


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--scene", choices=sorted(SCENES), default="office")
    ap.add_argument(
        "--sequences", nargs="+", default=None, help="default: every run of the scene"
    )
    ap.add_argument(
        "--camera-hz",
        type=float,
        default=1.0,
        help="colour+depth frames kept per second",
    )
    ap.add_argument("--map-from", default="office1-1")
    ap.add_argument(
        "--no-convert",
        action="store_true",
        help="keep the runs already converted under --data (map and stamps only)",
    )
    ap.add_argument(
        "--no-restamp",
        action="store_true",
        help="keep the scan stamps as recorded",
    )
    args = ap.parse_args(argv)
    data = args.data.expanduser().resolve()
    if args.no_convert:
        runs = args.sequences or [
            r for r in SCENES[args.scene][1] if (data / r / "laser_scan_front").is_dir()
        ]
    else:
        bags = download(data, args.scene)
        runs = args.sequences or [b.stem for b in bags]
        for run in runs:
            summary = convert(
                data / "raw" / "bags" / f"{run}.bag",
                data / run,
                camera_hz=args.camera_hz,
            )
            print(f"{run}: {summary}", flush=True)
    folder = draw_map(data, args.map_from)
    print(f"reference map drawn from {args.map_from} -> {folder}")
    if not args.no_restamp:
        # The map run's scans drew the map at their stamps: its own clock is
        # the reference the others are checked against.
        for run in runs:
            if run == args.map_from:
                continue
            shift = restamp_scans(data, run)
            note = f"moved {shift:+.3f} s" if shift is not None else "kept"
            print(f"{run}: scan stamps {note}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
