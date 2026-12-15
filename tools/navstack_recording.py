"""Lay out a nav-stack SLAM recording (``record_dir``) as a run the replay harness reads.

    python tools/navstack_recording.py <recording folder> <data root> [--lidar NAME] [--name RUN]

The recording is one folder ``slam_builtin/recorder.py`` wrote on the robot.
Written to ``<data root>/<run>/``, in the layout ``tools/vision_eval/lilocbench.py``
reads (as ``tools/fetch_iilabs3d.py`` writes it):

- ``lidar3d/``: the lidar's clouds, cropped to 25 m and -0.3..3 m in base_link,
  in the lidar's own frame, each stamped when SLAM timed it on the robot: by
  the driver's capture stamp where it had one, else when it was asked for.
- ``dingo_velocity_controller/odom.txt``: the odometry SLAM read.
- ``imu_tilt.txt``: the lean SLAM leveled by (``level_3d_clouds``).
- ``gt_poses.txt``: SLAM's own pose on the robot, live. NOT ground truth: a
  replay scored against it shows how far the replay strays from the robot.
  Without one, the odometry's pose.
- ``transformations.yaml`` (the lidar's mount as SLAM had it), a placeholder
  camera, ``challenge_starts.yaml``, and ``navstack_config.json``: the
  robot's SLAM settings.

Stamps are seconds on the wall clock (the recording's own clock, moved by the
difference it noted at the start). One lidar per run: a robot with several
gets one run per lidar.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.geom import conversions as conv  # noqa: E402
from tools.fetch_iilabs3d import (  # noqa: E402
    _PLACEHOLDER_K,
    CLOUD_RANGE_M,
    CLOUD_Z_BASE_M,
    _crop,
)
from tools.fetch_openloris import START_EVERY_S, START_LEAVES_S, _tf_entry  # noqa: E402


def _rows(path: Path) -> list:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break  # the last line of a recording cut off mid-write
    return out


def cloud_points(raw: bytes) -> tuple:
    """``(xyz (N, 3), time (N,))`` of a PCD as a driver sent it; time is 0 without a ``time`` field."""
    head = conv._pcd_head(raw)  # noqa: SLF001
    if head is None:
        return np.empty((0, 3)), np.empty(0)
    _text, fmt, body, fields, sizes, types, counts, npoints = head
    if fmt == "ascii":
        rows = [r.split() for r in body.decode("ascii").splitlines() if r.strip()]
        arr = np.array(rows, dtype=float) if rows else np.empty((0, len(fields)))
        col = {f: i for i, f in enumerate(fields)}
        xyz = arr[:, [col["x"], col["y"], col["z"]]] if len(arr) else np.empty((0, 3))
        t = arr[:, col["time"]] if "time" in col and len(arr) else np.zeros(len(xyz))
        return xyz.astype(float), t.astype(float)
    rec = conv._pcd_records(body, fields, sizes, types, counts, npoints)  # noqa: SLF001
    if rec is None or not {"x", "y", "z"} <= set(rec.dtype.names or ()):
        return np.empty((0, 3)), np.empty(0)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(float)
    t = rec["time"].astype(float) if "time" in rec.dtype.names else np.zeros(len(xyz))
    return xyz, t


def base_from_lidar(settings: dict) -> np.ndarray:
    """The lidar's mount as a 4x4 base_link-from-lidar, from SLAM's lidar settings."""
    out = np.eye(4)
    if settings.get("points_in_base_link"):
        return out
    out[:3, :3] = conv._mount_rotation(  # noqa: SLF001
        float(settings.get("theta", 0.0)),
        float(settings.get("pitch", 0.0)),
        float(settings.get("roll", 0.0)),
    )
    out[:3, 3] = [float(settings.get(k, 0.0)) for k in ("x", "y", "z")]
    return out


def _yaw_quat(yaw: float) -> tuple:
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def _odometry_rows(odom: list, wall) -> np.ndarray:
    """LILocBench's ``odom.txt`` rows from the readings: their pose, or the twist integrated."""
    rows = []
    x = y = yaw = 0.0
    prev_t = None
    for r in odom:
        t = r.get("t")
        if t is None:
            continue
        vx, vy, wz = (float(r.get(k) or 0.0) for k in ("vx", "vy", "vtheta"))
        if None not in (r.get("x"), r.get("y"), r.get("theta")):
            x, y, yaw = float(r["x"]), float(r["y"]), float(r["theta"])
        elif prev_t is not None:
            dt = min(max(t - prev_t, 0.0), 0.2)
            yaw += wz * dt
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        prev_t = t
        rows.append(
            [wall(t), x, y, 0.0, *_yaw_quat(yaw)]
            + [0.0] * 36
            + [vx, vy, 0.0, 0.0, 0.0, wz]
            + [0.0] * 36
        )
    return np.array(rows, dtype=float).reshape(-1, 86)


def convert(
    recording: Path, data_root: Path, *, lidar: str = "", name: str = ""
) -> dict:
    rec = Path(recording).expanduser()
    meta = json.loads((rec / "meta.json").read_text())
    if meta.get("format") != "nav-stack-recording":
        raise ValueError(f"{rec} is not a nav-stack recording")
    lidars = meta.get("lidars") or {}
    if not lidars:
        raise ValueError(f"{rec} has no lidar clouds")
    if not lidar:
        lidar = sorted(lidars)[0]
    if lidar not in lidars:
        raise ValueError(f"no lidar {lidar!r} in {rec}; it has {sorted(lidars)}")
    settings = lidars[lidar]["settings"] or {}
    if settings.get("cloud_frame") == "camera_optical":
        raise ValueError(f"{lidar} is a depth camera; the replay takes a lidar")
    file = lidars[lidar]["file"]
    shift = float(meta["started_wall"]) - float(meta["started_mono"])

    def wall(t: float) -> float:
        return float(t) + shift

    out = Path(data_root).expanduser() / (name or rec.name)
    out.mkdir(parents=True, exist_ok=True)
    bl_lidar = base_from_lidar(settings)

    # Clouds, each at the time SLAM gave it on the robot.
    index = _rows(rec / f"lidar-{file}.jsonl")
    blob = (rec / f"lidar-{file}.pcds").read_bytes()
    clouds = []
    for row in index:
        a, n = int(row["offset"]), int(row["bytes"])
        if a + n > len(blob):
            break
        when = row.get("captured")
        if when is None:
            when = row.get("sent")
        if when is None:
            when = row.get("got")
        if when is None:
            continue
        xyz, t = cloud_points(blob[a : a + n])
        ok = np.isfinite(xyz).all(axis=1)
        xyz, t = xyz[ok], t[ok]
        r = np.linalg.norm(xyz, axis=1)
        zb = xyz @ bl_lidar[2, :3] + bl_lidar[2, 3]
        keep = (
            (r > 0.0)
            & (r <= CLOUD_RANGE_M)
            & (zb >= CLOUD_Z_BASE_M[0])
            & (zb <= CLOUD_Z_BASE_M[1])
        )
        kept = _crop(xyz, bl_lidar)
        assert len(kept) == int(keep.sum())
        clouds.append((wall(when), kept.astype(np.float32), t[keep].astype(np.float32)))
    if not clouds:
        raise ValueError(f"no readable clouds from {lidar} in {rec}")
    clouds.sort(key=lambda c: c[0])
    cd = out / "lidar3d"
    cd.mkdir(exist_ok=True)
    sizes = np.array([len(c[1]) for c in clouds], dtype=np.int64)
    np.save(cd / "points.npy", np.concatenate([c[1] for c in clouds]).reshape(-1, 3))
    np.save(cd / "times.npy", np.concatenate([c[2] for c in clouds]))
    np.save(cd / "offsets.npy", np.concatenate([[0], np.cumsum(sizes)]))
    np.save(cd / "stamps.npy", np.array([c[0] for c in clouds], dtype=np.float64))
    (cd / "spec.yaml").write_text(
        yaml.safe_dump(
            {
                "frame": "lidar3d_link",
                "kept_range_m": CLOUD_RANGE_M,
                "kept_z_base_link_m": list(CLOUD_Z_BASE_M),
                "floor_z_base_link_m": 0.0,
            },
            sort_keys=False,
        )
    )

    # Odometry and the lean, as SLAM read them.
    odom = sorted(_rows(rec / "odom.jsonl"), key=lambda r: r.get("t") or 0.0)
    odom_rows = _odometry_rows(odom, wall)
    if not len(odom_rows):
        raise ValueError(f"no odometry in {rec}")
    (out / "dingo_velocity_controller").mkdir(exist_ok=True)
    np.savetxt(out / "dingo_velocity_controller" / "odom.txt", odom_rows, fmt="%.9f")
    tilt = [
        (wall(r["t"]), float(r["roll"]), float(r["pitch"]))
        for r in odom
        if r.get("t") is not None
        and r.get("roll") is not None
        and r.get("pitch") is not None
    ]
    if tilt:
        np.savetxt(out / "imu_tilt.txt", np.array(tilt), fmt="%.9f %.6f %.6f")
    elif (out / "imu_tilt.txt").exists():
        (out / "imu_tilt.txt").unlink()

    # SLAM's live pose as the reference, at the odometry reading it went with.
    poses = []
    for r in _rows(rec / "pose.jsonl"):
        t = r.get("odom_at") if r.get("odom_at") is not None else r.get("t")
        if t is None or None in (r.get("x"), r.get("y"), r.get("theta")):
            continue
        poses.append([wall(t), r["x"], r["y"], 0.0, *_yaw_quat(float(r["theta"]))])
    reference = "slam_live"
    if len(poses) < 2:
        reference = "odometry"
        poses = [[row[0], row[1], row[2], 0.0, *row[4:8]] for row in odom_rows]
    poses.sort(key=lambda p: p[0])
    np.savetxt(out / "gt_poses.txt", np.array(poses), fmt="%.9f")

    entries = [
        _tf_entry("base_link", "lidar3d_link", bl_lidar),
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
    span = float(poses[-1][0] - poses[0][0])
    starts = [0.0]
    while starts[-1] + START_EVERY_S <= span - START_LEAVES_S:
        starts.append(starts[-1] + START_EVERY_S)
    (out / "challenge_starts.yaml").write_text(yaml.safe_dump({"starts_s": starts}))
    (out / "navstack_config.json").write_text(json.dumps(meta.get("config"), indent=1))

    captured = sum(1 for row in index if row.get("captured") is not None)
    return {
        "run": str(out),
        "lidar": lidar,
        "clouds": len(clouds),
        "clouds_with_capture_stamp": captured,
        "points_per_cloud": int(np.median(sizes)),
        "odometry": len(odom_rows),
        "lean": len(tilt),
        "reference": reference,
        "seconds": round(span, 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "recording", type=Path, help="one folder under the robot's record_dir"
    )
    ap.add_argument("data_root", type=Path, help="where to write the run")
    ap.add_argument(
        "--lidar", default="", help="which lidar (default: the first by name)"
    )
    ap.add_argument("--name", default="", help="the run's name (default: the folder's)")
    a = ap.parse_args(argv)
    print(json.dumps(convert(a.recording, a.data_root, lidar=a.lidar, name=a.name)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
