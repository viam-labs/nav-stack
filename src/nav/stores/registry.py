"""Viam registry archive packages, with the module's own key.

A module is given its machine's API key (``VIAM_API_KEY`` / ``VIAM_API_KEY_ID``)
and its organization (``VIAM_PRIMARY_ORG_ID``). On tracer2a (2026-12-04) that
key could list and create packages in the organization but not delete them, so
every map saved to the registry is a version nobody on the robot can remove.

``check_access`` reports what the key may do, on the robot itself so the key
never leaves it. Creating its throwaway package is opt-in, as the key cannot
delete it again.
"""

from __future__ import annotations

import io
import os
import re
import tarfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

CHECK_PACKAGE_NAME = "nav-stack-key-check"
# The Viam CLI's ``packages upload`` sends 32 KiB pieces, and its request shape
# (no file list, a metadata struct) is the one the registry accepted: a first
# version listing the bundle's files, one with the wrong size, was refused
# with INTERNAL.
UPLOAD_MESSAGE_BYTES = 32 * 1024
_ENV_NAMES = (
    "VIAM_API_KEY_ID",
    "VIAM_API_KEY",
    "VIAM_MACHINE_ID",
    "VIAM_MACHINE_PART_ID",
    "VIAM_LOCATION_ID",
    "VIAM_PRIMARY_ORG_ID",
)
_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_ORG_ID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")


def parse_package(
    spec: str, default_org: Optional[str] = None
) -> Tuple[Optional[str], str]:
    """``"name"`` or ``"<org-id>/name"`` -> (org id or ``default_org``, name)."""
    spec = str(spec or "").strip()
    org, _, name = spec.rpartition("/")
    if org and not _ORG_ID_RE.match(org):
        raise ValueError(f"package {spec!r}: {org!r} is not an organization id")
    if not _PACKAGE_NAME_RE.match(name):
        raise ValueError(
            f"package {spec!r}: use a name of letters, digits, dashes or underscores, "
            "optionally after '<org-id>/'"
        )
    return (org or default_org), name


def default_org() -> Optional[str]:
    return os.environ.get("VIAM_PRIMARY_ORG_ID") or None


def package_name_for(machine: str, map_name: str) -> str:
    """A package name for ``map_name`` on ``machine``: ``tracer2a-office``.

    Anything a package name cannot hold (spaces, dots) becomes a dash. The
    machine is part of it so two robots with an "office" map do not save
    into one package.
    """
    raw = f"{machine}-{map_name}" if machine else map_name
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", raw)
    name = re.sub(r"-{2,}", "-", name).strip("-_")
    name = name[:100].rstrip("-_")
    if not _PACKAGE_NAME_RE.match(name):
        raise ValueError(f"cannot make a package name from {raw!r}")
    return name


async def machine_name() -> str:
    """This machine's name in Viam, for naming its packages.

    Asked of Viam with the module's own key; if that fails, the first part of
    the machine's address (``VIAM_MACHINE_FQDN``), then the start of its part
    id.
    """
    machine_id = os.environ.get("VIAM_MACHINE_ID")
    if machine_id:
        try:
            client = await _connect()
            try:
                robot = await client.app_client.get_robot(machine_id)
            finally:
                client.close()
            name = str(getattr(robot, "name", "") or "").strip()
            if name:
                return name
        except Exception:  # noqa: BLE001 - fall back to what the env says
            pass
    fqdn = os.environ.get("VIAM_MACHINE_FQDN") or ""
    if fqdn.split(".")[0]:
        return fqdn.split(".")[0]
    part = os.environ.get("VIAM_MACHINE_PART_ID") or ""
    return part[:8]


async def _connect():
    from viam.app.viam_client import ViamClient

    return await ViamClient.create_from_env_vars()


async def upload_package(
    path: Path,
    *,
    org_id: str,
    name: str,
    version: str,
) -> Dict[str, Any]:
    """Upload the ``.tar.gz`` at ``path`` as version ``version`` of archive ``name``."""
    from google.protobuf.struct_pb2 import Struct
    from viam.proto.app.packages import (
        CreatePackageRequest,
        PackageInfo,
        PackageServiceStub,
        PackageType,
    )

    metadata = Struct()
    metadata.update({"model_framework": "", "model_type": ""})
    client = await _connect()
    try:
        stub = PackageServiceStub(client._channel)
        async with stub.CreatePackage.open(metadata=client._metadata) as stream:
            info = PackageInfo(
                organization_id=org_id,
                name=name,
                version=version,
                type=PackageType.PACKAGE_TYPE_ARCHIVE,
                metadata=metadata,
            )
            await stream.send_message(CreatePackageRequest(info=info))
            with open(path, "rb") as fh:
                block = fh.read(UPLOAD_MESSAGE_BYTES)
                while block:
                    following = fh.read(UPLOAD_MESSAGE_BYTES)
                    await stream.send_message(
                        CreatePackageRequest(contents=block), end=not following
                    )
                    block = following
            reply = await stream.recv_message()
        return {
            "id": getattr(reply, "id", "") or f"{org_id}/{name}",
            "version": getattr(reply, "version", "") or version,
        }
    finally:
        client.close()


def _tiny_archive() -> bytes:
    body = b"Written by nav-stack's check_registry_access.\n"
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
        out[name] = f"refused: {describe_error(exc)}"
        return None
    out[name] = "ok"
    return result


def describe_error(exc: BaseException) -> str:
    status = getattr(exc, "status", None)
    message = getattr(exc, "message", None) or str(exc)
    return f"{getattr(status, 'name', type(exc).__name__)}: {message}"


async def check_access(
    org_id: Optional[str] = None, *, try_create: bool = False
) -> Dict[str, Any]:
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
    client = await _step(out, "connect", _connect)
    if client is None:
        return out
    try:
        org = org_id or default_org()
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
        if not try_create:
            out["create_package"] = (
                "skipped: pass try_create to test it; the package it makes may "
                "not be removable with this key"
            )
            return out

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
