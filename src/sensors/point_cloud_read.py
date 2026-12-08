"""Read a lidar's point cloud, asking its driver for only the points nav-stack keeps."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, MutableSet, Optional

from ..config import LidarConfig


async def read_point_cloud(
    cam: Any,
    lidar: LidarConfig,
    *,
    timeout: float,
    refused: MutableSet[str],
    log: Optional[Callable[[str], None]] = None,
) -> Any:
    """``GetPointCloud`` for ``lidar`` with ``extra.crop`` (see ``LidarConfig.driver_crop``).

    A driver that fails a read carrying the crop is asked again without it.
    When that read works, the driver is taken to refuse the crop: its name
    goes in ``refused`` and it is read whole from then on. A timeout is not
    a refusal and is raised as it is.
    """
    extra = None if lidar.name in refused else lidar.driver_crop()
    if extra is None:
        return await cam.get_point_cloud(timeout=timeout)
    try:
        return await cam.get_point_cloud(timeout=timeout, extra=extra)
    except (asyncio.CancelledError, TimeoutError):
        raise
    except Exception as exc:  # noqa: BLE001
        data = await cam.get_point_cloud(timeout=timeout)
        refused.add(lidar.name)
        if log is not None:
            log(
                f"lidar {lidar.name}: GetPointCloud with extra.crop failed ({exc}); "
                "reading whole clouds from it"
            )
        return data
