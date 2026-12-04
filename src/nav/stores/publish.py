"""Save maps to the Viam registry as new versions of archive packages.

After a ``save_map`` of a map whose ``maps`` entry has ``to`` (or a
``save_map`` given ``to``), the saved map is exported as a bundle (no camera
keyframes, no pose; ``bundle.export_map``) and uploaded as a new version of
that package, named after the save time in UTC. The module's own key may
create versions but not delete them, so every save adds one.

A save starts a map repair that can rewrite the map minutes later. When the
repair that followed a save is applied, the repaired map is uploaded as one
more version.

Uploads run in the background, one at a time per map; a save made during an
upload is uploaded after it. Each outcome is logged and kept in the map's
``metadata.json`` under ``registry``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from . import bundle, registry
from .record import MapRecord

LOGGER = logging.getLogger(__name__)

Upload = Callable[..., Awaitable[Dict[str, Any]]]
RepairState = Callable[[], Mapping[str, Any]]


@dataclass
class _Job:
    map_dir: Path
    org_id: str
    name: str
    saved_unix: float


class MapPublisher:
    def __init__(
        self,
        *,
        work_dir: Path,
        repair_state: Optional[RepairState] = None,
        upload: Upload = registry.upload_package,
        repair_poll_s: float = 5.0,
        repair_wait_s: float = 900.0,
    ):
        self.work_dir = Path(work_dir)
        self._repair_state = repair_state
        self._upload = upload
        self._repair_poll_s = repair_poll_s
        self._repair_wait_s = repair_wait_s
        self._pending: Dict[str, _Job] = {}
        self._tasks: Dict[str, asyncio.Task] = {}

    def request(self, map_dir: Path, package: str) -> Dict[str, Any]:
        """Queue an upload of the map in ``map_dir`` as saved just now."""
        org_id, name = registry.parse_package(package, registry.default_org())
        if not org_id:
            raise ValueError(
                f"no organization for package {package!r}: "
                "give '<org-id>/<name>' (VIAM_PRIMARY_ORG_ID is not set)"
            )
        key = str(Path(map_dir))
        self._pending[key] = _Job(Path(map_dir), org_id, name, time.time())
        task = self._tasks.get(key)
        if task is None or task.done():
            self._tasks[key] = asyncio.get_running_loop().create_task(self._run(key))
            state = "uploading"
        else:
            state = "queued after the upload in progress"
        return {"package": f"{org_id}/{name}", "state": state}

    async def wait_idle(self) -> None:
        while any(not t.done() for t in self._tasks.values()):
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    def cancel(self) -> None:
        for task in self._tasks.values():
            task.cancel()

    async def _run(self, key: str) -> None:
        while key in self._pending:
            job = self._pending.pop(key)
            await self._publish(job, reason="save")
            if await self._repair_applied_since(job.saved_unix):
                await self._publish(job, reason="repair")

    async def _repair_applied_since(self, saved_unix: float) -> bool:
        if self._repair_state is None:
            return False
        deadline = time.monotonic() + self._repair_wait_s
        while time.monotonic() < deadline:
            try:
                state = dict(self._repair_state())
            except Exception:  # noqa: BLE001 - no repair status: nothing to wait on
                return False
            if float(state.get("started_at") or 0.0) < saved_unix - 5.0:
                return False  # no repair since this save
            if state.get("state") != "running":
                return bool(state.get("applied"))
            await asyncio.sleep(self._repair_poll_s)
        return False

    async def _publish(self, job: _Job, *, reason: str) -> None:
        package = f"{job.org_id}/{job.name}"
        version = time.strftime("%Y-%m-%dT%H-%M-%SZ", time.gmtime())
        self.work_dir.mkdir(parents=True, exist_ok=True)
        path = self.work_dir / f".upload-{job.map_dir.name}-{version}.tar.gz"
        try:
            exported = await asyncio.to_thread(bundle.export_map, job.map_dir, path)
            sizes = [
                (name, (job.map_dir / name).stat().st_size)
                for name in exported["files"]
                if (job.map_dir / name).is_file()
            ]
            await self._upload(
                path,
                org_id=job.org_id,
                name=job.name,
                version=version,
                files=sizes,
            )
        except Exception as exc:  # noqa: BLE001 - recorded and logged, never raised
            error = registry.describe_error(exc)
            LOGGER.error(
                "map %r not saved to registry package %s: %s",
                job.map_dir.name,
                package,
                error,
            )
            self._record(job, {"last_error": error, "last_attempt_unix": time.time()})
            return
        finally:
            path.unlink(missing_ok=True)
        LOGGER.info(
            "saved map %r to registry package %s version %s (%d bytes, after %s)",
            job.map_dir.name,
            package,
            version,
            exported["bytes"],
            reason,
        )
        self._record(
            job,
            {
                "version": version,
                "uploaded_unix": time.time(),
                "bytes": exported["bytes"],
                "last_error": None,
            },
        )

    @staticmethod
    def _record(job: _Job, fields: Dict[str, Any]) -> None:
        def _apply(data: Dict[str, Any]) -> None:
            entry = dict(data.get("registry") or {})
            entry["package"] = f"{job.org_id}/{job.name}"
            entry.update(fields)
            data["registry"] = entry

        try:
            MapRecord(job.map_dir).update(_apply)
        except OSError as exc:
            LOGGER.warning("could not record the registry upload: %s", exc)
