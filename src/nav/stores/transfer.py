"""Move map bundles to and from the robot over DoCommand, in pieces.

A DoCommand travels as one message, with a size limit somewhere between a
browser and the module, and a map with its pose graph can be tens of MB. So a
bundle moves in base64 pieces of at most ``CHUNK_BYTES``:

* Download: ``export_map`` writes the bundle into ``exports/``, then
  ``read_export`` returns it piece by piece. Only files in ``exports/`` can be
  read this way.
* Upload: ``upload_begin`` with the bundle's size and SHA-256, ``upload_chunk``
  for each piece in order, then ``upload_finish``, which checks the size and
  hash before the bundle is imported (``bundle.import_map``).

Both folders sit beside ``maps_dir``. Exports are removed a day after they were
made and uploads an hour after their last piece, the next time either starts.
An upload in progress does not survive a module restart.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

CHUNK_BYTES = 1 << 20
MAX_UPLOAD_BYTES = 1 << 30
EXPORT_KEEP_S = 24 * 3600.0
UPLOAD_IDLE_S = 3600.0
# Room left on disk beyond the upload and its unpacked copy.
_DISK_MARGIN_BYTES = 64 << 20
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class _Upload:
    path: Path
    size: int
    sha256: str
    received: int = 0
    last_unix: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)


class Transfers:
    """Bundle downloads and uploads beside ``maps_dir`` (in its parent, ``base``)."""

    def __init__(self, base: Path):
        self.base = Path(base)
        self.exports_dir = self.base / "exports"
        self.uploads_dir = self.base / "uploads"
        self._uploads: Dict[str, _Upload] = {}
        self._lock = threading.Lock()

    # -- downloads ------------------------------------------------------------
    def new_export_path(self, map_name: str) -> Path:
        """Where ``export_map`` writes by default; drops exports over a day old."""
        self._prune(self.exports_dir, "*.tar.gz", EXPORT_KEEP_S)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return self.exports_dir / f"{map_name}-{stamp}.tar.gz"

    def read_export(
        self, path: str, offset: int = 0, length: int = CHUNK_BYTES
    ) -> Dict[str, Any]:
        target = Path(path).resolve()
        if target.parent != self.exports_dir.resolve() or not target.is_file():
            raise ValueError(f"{path} is not an export (see export_map)")
        size = target.stat().st_size
        if not 0 <= offset <= size:
            raise ValueError(f"offset {offset} is outside the export's {size} bytes")
        length = max(1, min(int(length), CHUNK_BYTES))
        with open(target, "rb") as fh:
            fh.seek(offset)
            data = fh.read(length)
        return {
            "data": base64.b64encode(data).decode("ascii"),
            "offset": offset,
            "bytes": size,
            "done": offset + len(data) >= size,
        }

    # -- uploads --------------------------------------------------------------
    def begin_upload(self, size: int, sha256: str) -> Dict[str, Any]:
        sha256 = sha256.strip().lower()
        if not 0 < size <= MAX_UPLOAD_BYTES:
            raise ValueError(f"an upload must be 1 byte to {MAX_UPLOAD_BYTES} bytes")
        if not _SHA256_RE.match(sha256):
            raise ValueError("sha256 must be the bundle's SHA-256 as 64 hex digits")
        self._drop_idle_uploads()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.uploads_dir).free
        if free < 2 * size + _DISK_MARGIN_BYTES:
            raise ValueError(
                f"not enough disk for a {size} byte upload ({free} bytes free)"
            )
        upload_id = uuid.uuid4().hex
        path = self.uploads_dir / f"{upload_id}.part"
        path.touch()
        with self._lock:
            self._uploads[upload_id] = _Upload(path=path, size=size, sha256=sha256)
        return {"upload_id": upload_id, "chunk_bytes": CHUNK_BYTES}

    def write_chunk(self, upload_id: str, offset: int, data: str) -> Dict[str, Any]:
        upload = self._get(upload_id)
        try:
            piece = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("data must be base64") from exc
        if len(piece) > CHUNK_BYTES:
            raise ValueError(f"a piece holds at most {CHUNK_BYTES} bytes")
        with upload.lock:
            if offset == upload.received:
                if upload.received + len(piece) > upload.size:
                    raise ValueError("more bytes than the upload declared")
                with open(upload.path, "ab") as fh:
                    fh.write(piece)
                upload.received += len(piece)
            elif offset + len(piece) != upload.received:
                # The same piece sent again after a lost reply is fine; the hash
                # check at the end catches a different one.
                raise ValueError(f"expected offset {upload.received}, got {offset}")
            upload.last_unix = time.time()
            return {"received": upload.received, "bytes": upload.size}

    def finish_upload(self, upload_id: str) -> Path:
        """The complete, verified bundle; the caller imports it, then ``discard``s it."""
        upload = self._get(upload_id)
        with upload.lock:
            with self._lock:
                self._uploads.pop(upload_id, None)
            if upload.received != upload.size:
                upload.path.unlink(missing_ok=True)
                raise ValueError(
                    f"upload incomplete: {upload.received} of {upload.size} bytes"
                )
            digest = hashlib.sha256()
            with open(upload.path, "rb") as fh:
                for block in iter(lambda: fh.read(CHUNK_BYTES), b""):
                    digest.update(block)
            if digest.hexdigest() != upload.sha256:
                upload.path.unlink(missing_ok=True)
                raise ValueError("upload damaged: its SHA-256 does not match")
            return upload.path

    def cancel_upload(self, upload_id: str) -> None:
        with self._lock:
            upload = self._uploads.pop(upload_id, None)
        if upload is not None:
            upload.path.unlink(missing_ok=True)

    @staticmethod
    def discard(path: Path) -> None:
        Path(path).unlink(missing_ok=True)

    # -- housekeeping ---------------------------------------------------------
    def _get(self, upload_id: str) -> _Upload:
        with self._lock:
            upload = self._uploads.get(str(upload_id))
        if upload is None:
            raise ValueError(
                f"no upload {upload_id!r}: it finished, was cancelled, "
                "sat idle for an hour or the module restarted"
            )
        return upload

    def _drop_idle_uploads(self) -> None:
        now = time.time()
        with self._lock:
            idle = [
                key
                for key, upload in self._uploads.items()
                if now - upload.last_unix > UPLOAD_IDLE_S
            ]
            dropped = [self._uploads.pop(key) for key in idle]
        for upload in dropped:
            upload.path.unlink(missing_ok=True)
        # Pieces left by a module restart.
        live = {u.path for u in self._uploads.values()}
        self._prune(self.uploads_dir, "*.part", UPLOAD_IDLE_S, keep=live)

    @staticmethod
    def _prune(
        folder: Path, pattern: str, max_age_s: float, keep: Optional[set] = None
    ) -> None:
        if not folder.is_dir():
            return
        cutoff = time.time() - max_age_s
        for path in folder.glob(pattern):
            if keep and path in keep:
                continue
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass
