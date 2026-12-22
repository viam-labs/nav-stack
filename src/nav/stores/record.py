"""One map's record: ``metadata.json`` in the map's folder.

It holds the map's name, when it was created and last edited, and what people
added to the map: locations, zones and routes. The rest of the folder is
written by SLAM (``map.pgm`` + ``map.yaml``, ``keyframes.npz``) or rewritten
every second (``last_pose.json``), and each of those stays in its own file.

Earlier versions kept locations, zones and routes in ``locations.json``,
``zones.json`` and ``routes.json``. Those files are read while
``metadata.json`` has no such section, and removed by the first write, which
carries all three.

A write goes to a temporary file that then replaces ``metadata.json``, so a
power cut leaves either the old record or the new one. One lock per record
makes each read-modify-write whole within the module's process.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

LOGGER = logging.getLogger(__name__)

FILENAME = "metadata.json"
# The registry package every save of this map uploads to (set_map_registry).
SAVE_TO_KEY = "save_to"
SECTIONS = ("locations", "zones", "routes")
# Keys older builds wrote that the record no longer keeps: the frame was always
# "map", and the resolution is the one in map.yaml.
_DROPPED_KEYS = ("resolution", "frame")

_locks: Dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = os.path.abspath(path)
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def write_json_atomic(path: Path, data: Any) -> None:
    """Write ``data`` as JSON so readers see the old file or the new, never half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class MapRecord:
    """Read and edit one map's ``metadata.json``."""

    def __init__(self, map_dir: Path):
        self.root = Path(map_dir)

    @property
    def path(self) -> Path:
        return self.root / FILENAME

    def legacy_path(self, section: str) -> Path:
        return self.root / f"{section}.json"

    def _read_file(self) -> Optional[Dict[str, Any]]:
        """The file's contents, ``{}`` when there is none, None when unreadable."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError:
            return None
        try:
            data = json.loads(text)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def is_readable(self) -> bool:
        """False when ``metadata.json`` exists but cannot be read as a record."""
        return self._read_file() is not None

    def _read_legacy(self, section: str) -> List[Dict[str, Any]]:
        path = self.legacy_path(section)
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOGGER.warning("%s is unreadable; reading it as empty", path)
            return []
        return raw if isinstance(raw, list) else []

    def read(self) -> Dict[str, Any]:
        """The record, with every section present (from the old files if need be)."""
        data = self._read_file()
        if data is None:
            LOGGER.warning("%s is unreadable; reading it as empty", self.path)
            data = {}
        for section in SECTIONS:
            if not isinstance(data.get(section), list):
                data[section] = self._read_legacy(section)
        return data

    def section(self, name: str) -> List[Dict[str, Any]]:
        return list(self.read()[name])

    def update(self, mutate: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
        """Apply ``mutate`` to the current record and write it back.

        Stamps the folder's name and the edit time, and removes the older
        per-section files once their contents are in the record.
        """
        with _lock_for(self.path):
            if self._read_file() is None:
                aside = self.path.with_name(f"{FILENAME}.unreadable-{int(time.time())}")
                os.replace(self.path, aside)
                LOGGER.warning(
                    "moved unreadable %s aside to %s; starting a new record",
                    self.path,
                    aside.name,
                )
            data = self.read()
            mutate(data)
            now = time.time()
            data["name"] = self.root.name
            data.setdefault("created_unix", now)
            data["updated_unix"] = now
            for key in _DROPPED_KEYS:
                data.pop(key, None)
            write_json_atomic(self.path, data)
            for section in SECTIONS:
                self.legacy_path(section).unlink(missing_ok=True)
            return data

    def write_section(self, name: str, items: List[Dict[str, Any]]) -> None:
        def _set(data: Dict[str, Any]) -> None:
            data[name] = items

        self.update(_set)
