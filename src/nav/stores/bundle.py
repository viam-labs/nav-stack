"""Copy a whole map between robots: export a map folder as one bundle, import one.

A bundle is a ``.tar.gz`` (or a folder, which is what an unpacked registry
archive is) holding a nav-stack map folder's files, at its top level or inside
one folder:

* ``map.pgm`` + ``map.yaml``: the occupancy grid (required).
* ``metadata.json``: the map's locations, zones and routes (``record.py``).
  Bundles made by copying an older map folder may carry ``locations.json``,
  ``zones.json`` and ``routes.json`` instead; those are read the same way.
* ``keyframes.npz``: the pose graph saved with that exact ``map.pgm``.
* ``height_bands.npz``: with lidars at several heights, each height's grid,
  saved with that exact ``map.pgm``.
* ``vision_keyframes.npz``: camera keyframes for finding a lost robot. Matches
  the cameras that recorded it, so export leaves it out unless asked.
* ``last_pose.json``: where the robot was. Only right on the robot that made it,
  so both export and import leave it out unless asked.

The robot's own ``sensor_calibration.json`` sits outside map folders and is
never part of a bundle.

Import is a one-time copy: the bundle is unpacked into a hidden folder beside
the maps, checked there, and only then moved into place, so a bad bundle never
replaces anything.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from ...slam_builtin import band_store, graph_store
from ..localize.global_localize import load_occupancy_from_map_dir, parse_map_yaml
from .maps import MapStore, validate_map_name
from .record import FILENAME as RECORD_FILENAME
from .record import SAVE_TO_KEY, SECTIONS, MapRecord

GRID_FILES = ("map.pgm", "map.yaml")
KEYFRAMES_FILE = graph_store.KEYFRAMES_FILENAME
BANDS_FILE = band_store.BANDS_FILENAME
CAMERA_FILE = "vision_keyframes.npz"
POSE_FILE = "last_pose.json"
LEGACY_RECORD_FILES = tuple(f"{section}.json" for section in SECTIONS)


def _now_stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _keyframes_image_sha1(path: Path) -> Optional[str]:
    """The ``map.pgm`` hash a ``keyframes.npz`` or ``height_bands.npz`` was saved with."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return str(z["image_sha1"])
    except (OSError, KeyError, ValueError):
        return None


# -- export -------------------------------------------------------------------


def export_map(
    map_dir: Path,
    dest: Path,
    *,
    include_camera: bool = False,
    include_pose: bool = False,
) -> Dict[str, Any]:
    """Write the map in ``map_dir`` as it was last saved to the ``.tar.gz`` ``dest``."""
    map_dir = Path(map_dir)
    for name in GRID_FILES:
        if not (map_dir / name).is_file():
            raise ValueError(f"map {map_dir.name!r} has no {name}; save it first")
    notes: List[str] = []

    # map.pgm and keyframes.npz are written one after the other by a save, so
    # read them together and check they belong to each other.
    image, keyframes = _read_matching_grid(map_dir, notes)
    record = MapRecord(map_dir).read()

    members: List[Tuple[str, Any]] = [
        ("map.pgm", image),
        ("map.yaml", (map_dir / "map.yaml").read_bytes()),
        (RECORD_FILENAME, json.dumps(record, indent=2).encode("utf-8")),
    ]
    if keyframes is not None:
        members.append((KEYFRAMES_FILE, keyframes))
    bands_path = map_dir / BANDS_FILE
    if bands_path.is_file():
        # Written right after map.pgm by the same save.
        if _keyframes_image_sha1(bands_path) == hashlib.sha1(image).hexdigest():
            members.append((BANDS_FILE, bands_path.read_bytes()))
        else:
            notes.append(f"{BANDS_FILE}: left out, saved for a different map.pgm")
    for wanted, name in ((include_camera, CAMERA_FILE), (include_pose, POSE_FILE)):
        if wanted:
            if (map_dir / name).is_file():
                members.append((name, map_dir / name))
            else:
                notes.append(f"{name}: not in this map")

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    try:
        with tarfile.open(tmp, "w:gz") as tf:
            for name, content in members:
                _add_member(tf, name, content)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    digest = hashlib.sha256()
    with open(dest, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return {
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "sha256": digest.hexdigest(),
        "files": [name for name, _ in members],
        "notes": notes,
    }


def _read_matching_grid(
    map_dir: Path, notes: List[str]
) -> Tuple[bytes, Optional[bytes]]:
    keyframes_path = map_dir / KEYFRAMES_FILE
    for attempt in range(3):
        image = (map_dir / "map.pgm").read_bytes()
        if not keyframes_path.is_file():
            return image, None
        keyframes = keyframes_path.read_bytes()
        sha1 = _keyframes_image_sha1(keyframes_path)
        if sha1 == hashlib.sha1(image).hexdigest():
            return image, keyframes
        if attempt < 2:
            time.sleep(0.5)  # a save may be between its two writes
    notes.append(f"{KEYFRAMES_FILE}: left out, saved for a different map.pgm")
    return image, None


def _add_member(tf: tarfile.TarFile, name: str, content: Any) -> None:
    info = tarfile.TarInfo(name)
    info.mtime = int(time.time())
    info.mode = 0o644
    if isinstance(content, Path):
        stat = content.stat()
        info.size = stat.st_size
        info.mtime = int(stat.st_mtime)
        with open(content, "rb") as fh:
            tf.addfile(info, fh)
        return
    info.size = len(content)
    tf.addfile(info, io.BytesIO(content))


# -- import -------------------------------------------------------------------


def import_map(
    store: MapStore,
    source: Path,
    *,
    name: Optional[str] = None,
    overwrite: bool = False,
    keep_pose: bool = False,
    live_map: Optional[str] = None,
) -> Dict[str, Any]:
    """Copy the bundle at ``source`` into ``store`` as map ``name``.

    ``name`` defaults to the name in the bundle's record, else the bundle's
    file or folder name. An existing map is refused unless ``overwrite``; then
    it is kept beside the new one as ``<name>-before-import-<time>``. The map
    SLAM is running on (``live_map``) is never replaced.
    """
    source = Path(source)
    if not source.exists():
        raise ValueError(f"{source} does not exist")
    store.maps_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=store.maps_dir, prefix=".import-"))
    try:
        notes: List[str] = []
        copied = _unpack(source, staging, keep_pose=keep_pose, notes=notes)
        _check_grid(staging)
        record = MapRecord(staging)
        if record.path.exists() and not record.is_readable():
            raise ValueError(f"{RECORD_FILENAME} in {source} is unreadable")
        _check_keyframes(staging, copied, notes)

        name = validate_map_name(name or _default_name(record, source))
        handle = store.handle(name)
        replaced = None
        if handle.exists():
            if live_map == name:
                raise ValueError(
                    f"map {name!r} is the one SLAM is running on; "
                    "switch to another map before replacing it"
                )
            if not overwrite:
                raise ValueError(
                    f"map {name!r} already exists; pass overwrite to replace it"
                )
            replaced = _backup_name(name)
            handle.root.rename(store.maps_dir / replaced)
        staging.rename(handle.root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    imported = {"from": str(source), "unix": time.time()}

    def _stamp(data: Dict[str, Any]) -> None:
        data["imported"] = imported
        # Where the robot that made the bundle saved it is not where this one does.
        data.pop("registry", None)
        # Nor where it uploaded every save: this robot decides that itself.
        data.pop(SAVE_TO_KEY, None)

    MapRecord(handle.root).update(_stamp)
    return {
        "map": name,
        "files": sorted(p.name for p in handle.root.iterdir()),
        "replaced": replaced,
        "notes": notes,
    }


def _default_name(record: MapRecord, source: Path) -> str:
    recorded = record.read().get("name")
    if isinstance(recorded, str) and recorded.strip():
        return recorded
    stem = source.name
    for suffix in (".tar.gz", ".tgz", ".tar"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _backup_name(name: str) -> str:
    suffix = f"-before-import-{_now_stamp()}"
    return validate_map_name(name[: 64 - len(suffix)] + suffix)


def _wanted(keep_pose: bool) -> Tuple[str, ...]:
    names = (
        *GRID_FILES,
        RECORD_FILENAME,
        KEYFRAMES_FILE,
        BANDS_FILE,
        CAMERA_FILE,
        *LEGACY_RECORD_FILES,
    )
    return (*names, POSE_FILE) if keep_pose else names


def _unpack(
    source: Path, staging: Path, *, keep_pose: bool, notes: List[str]
) -> List[str]:
    """Copy the bundle's map files into ``staging``; returns their names."""
    wanted = _wanted(keep_pose)
    if source.is_dir():
        root = _map_folder(source)
        files = {
            p.name: p for p in root.iterdir() if p.is_file() and not p.is_symlink()
        }
        _note_skipped(files, wanted, keep_pose, notes)
        for name in wanted:
            if name in files:
                shutil.copy2(files[name], staging / name)
        return [n for n in wanted if n in files]

    if not tarfile.is_tarfile(source):
        raise ValueError(f"{source} is neither a folder nor a .tar.gz")
    with tarfile.open(source, "r:*") as tf:
        members = _bundle_members(tf)
        _note_skipped(members, wanted, keep_pose, notes)
        for name in wanted:
            member = members.get(name)
            if member is None:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            with fh, open(staging / name, "wb") as out:
                shutil.copyfileobj(fh, out)
            os.utime(staging / name, (member.mtime, member.mtime))
        return [n for n in wanted if n in members]


def _map_folder(source: Path) -> Path:
    """``source`` itself, or the one folder inside it, whichever holds map.yaml."""
    if (source / "map.yaml").is_file():
        return source
    inner = [p for p in source.iterdir() if p.is_dir() and (p / "map.yaml").is_file()]
    if len(inner) == 1:
        return inner[0]
    raise ValueError(f"no map.yaml in {source} or in exactly one folder inside it")


def _bundle_members(tf: tarfile.TarFile) -> Dict[str, tarfile.TarInfo]:
    """Regular files at the archive's top level, or in its one folder with map.yaml."""
    by_folder: Dict[str, Dict[str, tarfile.TarInfo]] = {}
    for member in _regular_files(tf):
        parts = PurePosixPath(member.name).parts
        if parts and parts[0] == ".":
            parts = parts[1:]
        if len(parts) == 1:
            by_folder.setdefault("", {})[parts[0]] = member
        elif len(parts) == 2:
            by_folder.setdefault(parts[0], {})[parts[1]] = member
    if "map.yaml" in by_folder.get("", {}):
        return by_folder[""]
    inner = [files for key, files in by_folder.items() if key and "map.yaml" in files]
    if len(inner) == 1:
        return inner[0]
    raise ValueError("no map.yaml at the bundle's top level or in exactly one folder")


def _regular_files(tf: tarfile.TarFile) -> Iterator[tarfile.TarInfo]:
    for member in tf.getmembers():
        path = PurePosixPath(member.name)
        if member.isreg() and not path.is_absolute() and ".." not in path.parts:
            yield member


def _note_skipped(
    present: Dict[str, Any], wanted: Tuple[str, ...], keep_pose: bool, notes: List[str]
) -> None:
    skipped = sorted(n for n in present if n not in wanted)
    if POSE_FILE in skipped and not keep_pose:
        notes.append(
            f"{POSE_FILE}: left out (pass keep_pose on the robot that made it)"
        )
        skipped.remove(POSE_FILE)
    if skipped:
        notes.append("not part of a map, left out: " + ", ".join(skipped))


def _check_grid(staging: Path) -> None:
    for name in GRID_FILES:
        if not (staging / name).is_file():
            raise ValueError(f"the bundle has no {name}")
    meta = parse_map_yaml((staging / "map.yaml").read_text(encoding="utf-8"))
    image = meta.get("image", "map.pgm")
    if image != "map.pgm":
        raise ValueError(
            f"map.yaml names image {image!r}; a nav-stack map uses map.pgm"
        )
    resolution = meta.get("resolution")
    origin = meta.get("origin")
    if not isinstance(resolution, (int, float)) or not 0 < float(resolution) < 10:
        raise ValueError(f"map.yaml resolution {resolution!r} is not a size in meters")
    if not (
        isinstance(origin, list)
        and len(origin) == 3
        and all(math.isfinite(v) for v in origin)
    ):
        raise ValueError(f"map.yaml origin {origin!r} is not [x, y, yaw]")
    if origin[2] != 0:
        raise ValueError(
            "map.yaml has a rotated origin, which nav-stack maps never have"
        )
    try:
        loaded = load_occupancy_from_map_dir(staging)
    except ValueError as exc:
        raise ValueError(f"map.pgm is unreadable: {exc}") from exc
    if loaded is None or loaded.grid.size == 0:
        raise ValueError("map.pgm is unreadable")


def _check_keyframes(staging: Path, copied: List[str], notes: List[str]) -> None:
    """Drop a pose graph or height grids saved for a different ``map.pgm``."""
    for name in (KEYFRAMES_FILE, BANDS_FILE):
        path = staging / name
        if name not in copied:
            continue
        if _keyframes_image_sha1(path) != graph_store.file_sha1(staging / "map.pgm"):
            path.unlink()
            copied.remove(name)
            notes.append(f"{name}: left out, saved for a different map.pgm")
