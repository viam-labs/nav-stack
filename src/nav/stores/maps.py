"""Local multi-map store.

Layout on disk::

    <maps_dir>/
        state.json                 # { "active_map": "<name>" }
        sensor_calibration.json    # learned scan delay and odometry scale (the robot's)
        <map_name>/
            metadata.json          # name, times, locations, zones, routes (record.py)
            map.yaml / map.pgm     # occupancy grid
            keyframes.npz          # builtin pose graph saved with map.pgm
            height_bands.npz       # builtin per-height grids saved with map.pgm
            vision_keyframes.npz   # camera keyframes for lost-pose recovery
            pre_repair/            # files replaced by the last map repair
            last_pose.json         # last known map pose (module restart seed)
            map.posegraph          # optional legacy pose-graph file
            map.data               # optional legacy data file

Locations, zones, and routes are intentionally scoped to a map: switching the
active map switches them too.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..localize.global_localize import parse_map_yaml
from ..naming import validate_name
from .record import MapRecord, write_json_atomic


def validate_map_name(name: str) -> str:
    return validate_name(name, "map")


class MapHandle:
    """Filesystem handle for a single map's directory."""

    def __init__(self, root: Path):
        self.root = root

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def posegraph_path(self) -> Path:
        # Legacy serialization may write <stem>.posegraph and <stem>.data.
        return self.root / "map.posegraph"

    @property
    def serialization_stem(self) -> Path:
        return self.root / "map"

    @property
    def record(self) -> MapRecord:
        return MapRecord(self.root)

    @property
    def occupancy_yaml_path(self) -> Path:
        return self.root / "map.yaml"

    @property
    def last_pose_path(self) -> Path:
        return self.root / "last_pose.json"

    def exists(self) -> bool:
        return self.root.is_dir()

    def has_serialized_map(self) -> bool:
        return self.posegraph_path.exists()

    def has_occupancy_map(self) -> bool:
        """True when ``map.yaml`` + ``map.pgm`` exist (builtin SLAM / export)."""
        return self.occupancy_yaml_path.exists() and (self.root / "map.pgm").exists()

    def has_any_map(self) -> bool:
        return self.has_serialized_map() or self.has_occupancy_map()

    def clear_serialized_data(self) -> None:
        """Remove map serialization and exported occupancy grid files."""
        for path in (
            self.posegraph_path,
            Path(str(self.serialization_stem) + ".data"),
            self.occupancy_yaml_path,
            self.root / "map.pgm",
            self.root / "keyframes.npz",
            self.root / "height_bands.npz",
            # Written by builds that stored vision landmarks; nothing reads it.
            self.root / "embedding_landmarks.npz",
            self.root / "place_index.npz",
            self.root / "vision_keyframes.npz",
            self.last_pose_path,
        ):
            if path.exists():
                path.unlink()
        shutil.rmtree(self.root / "pre_repair", ignore_errors=True)

    def resolution(self) -> Optional[float]:
        """Meters per cell from ``map.yaml``; None before the first save."""
        try:
            value = parse_map_yaml(self.occupancy_yaml_path.read_text()).get(
                "resolution"
            )
        except OSError:
            return None
        return float(value) if isinstance(value, (int, float)) else None

    def summary(self) -> Dict[str, Any]:
        """What ``list_maps`` reports about this map."""
        record = self.record.read()
        updated = record.get("updated_unix")
        for name in ("map.pgm", "keyframes.npz"):
            try:
                saved = (self.root / name).stat().st_mtime
            except OSError:
                continue
            updated = saved if updated is None else max(updated, saved)
        out: Dict[str, Any] = {
            "name": self.name,
            "created_unix": record.get("created_unix"),
            "updated_unix": updated,
            "resolution": self.resolution(),
            "frame": "map",
        }
        if isinstance(record.get("registry"), dict):
            # The last save to a registry package (publish.py).
            out["registry"] = record["registry"]
        return out


class MapStore:
    def __init__(self, maps_dir: str):
        self.maps_dir = Path(maps_dir).expanduser()
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self.maps_dir / "state.json"

    # -- state ---------------------------------------------------------------
    def _read_state(self) -> Dict:
        if self._state_path.exists():
            try:
                return json.loads(self._state_path.read_text())
            except json.JSONDecodeError:
                pass
        return {}

    def _write_state(self, state: Dict) -> None:
        write_json_atomic(self._state_path, state)

    # -- queries -------------------------------------------------------------
    def list_maps(self) -> List[Dict]:
        out: List[Dict] = []
        active = self.get_active_map_name()
        for child in sorted(self.maps_dir.iterdir()):
            # A hidden folder is an import still being checked (bundle.py).
            if not child.is_dir() or child.name.startswith("."):
                continue
            handle = MapHandle(child)
            out.append(
                {
                    **handle.summary(),
                    "active": child.name == active,
                    "has_map": handle.has_any_map(),
                    "has_posegraph": handle.has_serialized_map(),
                    "has_occupancy": handle.has_occupancy_map(),
                }
            )
        return out

    def handle(self, name: str) -> MapHandle:
        return MapHandle(self.maps_dir / validate_map_name(name))

    def get_active_map_name(self) -> Optional[str]:
        return self._read_state().get("active_map")

    def active_handle(self) -> Optional[MapHandle]:
        name = self.get_active_map_name()
        if not name:
            return None
        handle = self.handle(name)
        return handle if handle.exists() else None

    # -- mutations -----------------------------------------------------------
    def create_map(self, name: str) -> MapHandle:
        name = validate_map_name(name)
        handle = self.handle(name)
        if handle.exists():
            raise ValueError(f"map {name!r} already exists")
        handle.root.mkdir(parents=True)
        handle.record.update(lambda _data: None)
        return handle

    def get_or_create_map(self, name: str) -> MapHandle:
        handle = self.handle(name)
        if not handle.exists():
            return self.create_map(name)
        return handle

    def set_active_map(self, name: str) -> MapHandle:
        handle = self.handle(name)
        if not handle.exists():
            raise ValueError(f"map {name!r} does not exist")
        state = self._read_state()
        state["active_map"] = handle.name
        self._write_state(state)
        return handle

    def rename_map(self, old: str, new: str) -> MapHandle:
        old_handle = self.handle(old)
        if not old_handle.exists():
            raise ValueError(f"map {old!r} does not exist")
        new_name = validate_map_name(new)
        new_handle = self.handle(new_name)
        if new_handle.exists():
            raise ValueError(f"map {new_name!r} already exists")
        old_handle.root.rename(new_handle.root)
        new_handle.record.update(lambda _data: None)
        state = self._read_state()
        if state.get("active_map") == old_handle.name:
            state["active_map"] = new_name
            self._write_state(state)
        return new_handle

    def delete_map(self, name: str) -> None:
        handle = self.handle(name)
        if not handle.exists():
            raise ValueError(f"map {name!r} does not exist")
        shutil.rmtree(handle.root)
        state = self._read_state()
        if state.get("active_map") == handle.name:
            state.pop("active_map", None)
            self._write_state(state)
