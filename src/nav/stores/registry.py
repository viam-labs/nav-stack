"""What the module's own Viam key may do with registry packages.

Saving a map to the registry means creating a package in the organization. A
module is given its machine's API key (``VIAM_API_KEY`` / ``VIAM_API_KEY_ID``),
and a machine-scoped key may or may not be allowed that. ``check_access`` finds
out on the robot itself, so the key never leaves it: it lists the
organization's archive packages, creates a tiny throwaway one and deletes it
again, and reports each step's outcome (never the key).
"""

from __future__ import annotations

import io
import os
import tarfile
import time
from typing import Any, Awaitable, Callable, Dict, Optional

CHECK_PACKAGE_NAME = "nav-stack-key-check"
_ENV_NAMES = (
    "VIAM_API_KEY_ID",
    "VIAM_API_KEY",
    "VIAM_MACHINE_ID",
    "VIAM_MACHINE_PART_ID",
    "VIAM_LOCATION_ID",
    "VIAM_PRIMARY_ORG_ID",
)


def _tiny_archive() -> bytes:
    body = b"Written by nav-stack's check_registry_access, then deleted.\n"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("README.txt")
        info.size = len(body)
        info.mtime = int(time.time())
        tf.addfile(info, io.BytesIO(body))
    return buf.getvalue()


async def _step(out: Dict[str, Any], name: str, call: Callable[[], Awaitable[Any]]):
    try:
        result = await call()
    except Exception as exc:  # noqa: BLE001 - every failure is the answer here
        status = getattr(exc, "status", None)
        message = getattr(exc, "message", None) or str(exc)
        label = getattr(status, "name", type(exc).__name__)
        out[name] = f"refused: {label}: {message}"
        return None
    out[name] = "ok"
    return result


async def check_access(org_id: Optional[str] = None) -> Dict[str, Any]:
    from viam.app.viam_client import ViamClient
    from viam.proto.app.packages import (
        CreatePackageRequest,
        DeletePackageRequest,
        FileInfo,
        ListPackagesRequest,
        PackageInfo,
        PackageServiceStub,
        PackageType,
    )

    out: Dict[str, Any] = {
        "env_set": [name for name in _ENV_NAMES if os.environ.get(name)],
    }
    client = await _step(out, "connect", ViamClient.create_from_env_vars)
    if client is None:
        return out
    try:
        org = org_id or os.environ.get("VIAM_PRIMARY_ORG_ID")
        out["org_from"] = (
            "argument" if org_id else "VIAM_PRIMARY_ORG_ID" if org else "location"
        )
        if not org:
            location = await _step(
                out,
                "get_location",
                lambda: client.app_client.get_location(
                    os.environ.get("VIAM_LOCATION_ID")
                ),
            )
            orgs = list(getattr(location, "organizations", []) or [])
            primary = [o for o in orgs if getattr(o, "primary", False)] or orgs
            org = primary[0].organization_id if primary else None
        if not org:
            out["result"] = "no organization to check against"
            return out
        out["org_id"] = org

        stub = PackageServiceStub(client._channel)
        meta = client._metadata
        listed = await _step(
            out,
            "list_packages",
            lambda: stub.ListPackages(
                ListPackagesRequest(
                    organization_id=org, type=PackageType.PACKAGE_TYPE_ARCHIVE
                ),
                metadata=meta,
            ),
        )
        if listed is not None:
            out["archive_packages"] = len(listed.packages)

        contents = _tiny_archive()
        version = str(int(time.time()))

        async def create():
            async with stub.CreatePackage.open(metadata=meta) as stream:
                info = PackageInfo(
                    organization_id=org,
                    name=CHECK_PACKAGE_NAME,
                    version=version,
                    type=PackageType.PACKAGE_TYPE_ARCHIVE,
                    files=[FileInfo(name="README.txt", size=len(contents))],
                )
                await stream.send_message(CreatePackageRequest(info=info))
                await stream.send_message(
                    CreatePackageRequest(contents=contents), end=True
                )
                return await stream.recv_message()

        created = await _step(out, "create_package", create)
        if created is not None:
            package_id = getattr(created, "id", "") or f"{org}/{CHECK_PACKAGE_NAME}"
            out["created"] = f"{package_id}@{version}"
            await _step(
                out,
                "delete_package",
                lambda: stub.DeletePackage(
                    DeletePackageRequest(
                        id=package_id,
                        version=version,
                        type=PackageType.PACKAGE_TYPE_ARCHIVE,
                    ),
                    metadata=meta,
                ),
            )
        out["result"] = (
            "this key can save maps to the registry"
            if out.get("create_package") == "ok"
            else "this key cannot save maps to the registry"
        )
        return out
    finally:
        client.close()
