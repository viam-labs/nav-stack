"""Read a lidar's point cloud, asking its driver for only the points nav-stack keeps."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, MutableMapping, MutableSet, Optional

from ..config import LidarConfig

# A driver is taken to refuse the crop after this many reads carrying it fail
# while the same read without it works.
REFUSALS_TO_GIVE_UP = 3

# Errors that say the connection failed, not that the driver rejected the
# request. On G2-Genie a module restart's first reads failed with "Received
# GOAWAY frame" and later "Connection lost", and each was taken for a refusal:
# SLAM and nav read whole clouds for the rest of the session.
_TRANSIENT = (
    "connection",
    "goaway",
    "unavailable",
    "deadline",
    "timed out",
    "timeout",
    "reset",
    "closed",
    "broken pipe",
    "eof",
    "not initialized",
    "not ready",
)


def _transient(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(word in text for word in _TRANSIENT)


async def read_point_cloud(
    cam: Any,
    lidar: LidarConfig,
    *,
    timeout: float,
    refused: MutableSet[str],
    strikes: Optional[MutableMapping[str, int]] = None,
    log: Optional[Callable[[str], None]] = None,
    stamp: bool = False,
) -> Any:
    """``GetPointCloud`` for ``lidar`` with ``extra.crop`` (see ``LidarConfig.driver_crop``).

    ``stamp`` also asks for ``extra.stamp``: a driver that knows it begins the
    PCD with ``# stamp_ns <n>``, when the cloud's first point was measured
    (``conv.pcd_sweep_middle_s``); others ignore it.

    A read carrying ``extra`` that fails is tried again without it. When that
    read works and the error was not the connection's, it counts against the
    driver (``strikes``); at ``REFUSALS_TO_GIVE_UP`` the driver is taken to
    refuse ``extra``, its name goes in ``refused``, and it is read plain from
    then on. A read with ``extra`` that works clears its count. A timeout is
    raised as it is.
    """
    name = lidar.name
    extra = None
    if name not in refused:
        extra = dict(lidar.driver_crop() or {})
        if stamp:
            extra["stamp"] = True
        extra = extra or None
    if extra is None:
        return await cam.get_point_cloud(timeout=timeout)
    try:
        data = await cam.get_point_cloud(timeout=timeout, extra=extra)
    except (asyncio.CancelledError, asyncio.TimeoutError, TimeoutError):
        raise
    except Exception as exc:  # noqa: BLE001
        data = await cam.get_point_cloud(timeout=timeout)
        if _transient(exc):
            return data
        count = 1 if strikes is None else strikes.get(name, 0) + 1
        if strikes is not None:
            strikes[name] = count
        if strikes is None or count >= REFUSALS_TO_GIVE_UP:
            refused.add(name)
            if log is not None:
                log(
                    f"lidar {name}: GetPointCloud with extra {sorted(extra)} failed "
                    f"{count} times ({exc}); reading it without extra from now on"
                )
        return data
    if strikes is not None:
        strikes.pop(name, None)
    return data
