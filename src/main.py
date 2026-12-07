"""Module entrypoint.

Registers the nav-stack resource models with the Viam module server.

Builtin SLAM + builtin navigation only.
"""

from __future__ import annotations

import asyncio
import sys

from viam.module.module import Module

from .models.explore import ExploreService
from .models.explore_view import ExploreView
from .models.nav_camera import NavCamera
from .models.navigation import NavigationService
from .models.navigation_external import ExternalNavigationService
from .models.rplidar_shm import RPLidarShm
from .models.shm_pointcloud import ShmPointCloud
from .models.sim_base import SimBase
from .models.slam import SlamService
from .models.wit_imu import WitImu

# SLAM ticks, nav, the lidar/IMU readers and the module event loop share one
# GIL. A pure-Python planner flood holds it for seconds; at the default 5 ms
# switch interval every event-loop step behind it waits ~5 ms, so SLAM's
# 80 ms odometry reads time out for the whole plan and turns made meanwhile
# are dropped. 0.5 ms keeps those reads ~15 ms with no planner slowdown.
_GIL_SWITCH_INTERVAL_S = 0.0005


def stop_parent_connection_check(parent: object) -> bool:
    """Stop the SDK's periodic check on the module's viam-server connection.

    The SDK pings its parent every 10 s, three tries of 1 s each, and on a
    miss closes the channel, failing every call in flight, then reconnects.
    A module's parent is viam-server over a local socket, and viam-server
    restarts the module if it goes away, so the check only ever fires
    falsely: when SLAM's numeric work starves this process's event loop for
    a few seconds. On G2-Genie (2026-12-07) that closed the channel under a
    Base.SetVelocity mid-drive, and the chassis drove its last twist for
    1.3 s with nothing steering it.
    """
    task = getattr(parent, "_check_connection_task", None)
    if task is None or task.done():
        return False
    task.cancel()
    return True


class NavStackModule(Module):
    """``Module`` whose connection to viam-server is never dropped by a missed ping."""

    async def _connect_to_parent(self):
        await super()._connect_to_parent()
        if stop_parent_connection_check(self.parent):
            self.logger.info(
                "module: parent connection check off; viam-server restarts the "
                "module if the connection really goes"
            )


async def main() -> None:
    sys.setswitchinterval(_GIL_SWITCH_INTERVAL_S)
    module = NavStackModule.from_args()
    from .runtime import set_module

    set_module(module)
    module.add_model_from_registry(SlamService.API, SlamService.MODEL)
    module.add_model_from_registry(NavigationService.API, NavigationService.MODEL)
    module.add_model_from_registry(
        ExternalNavigationService.API, ExternalNavigationService.MODEL
    )
    module.add_model_from_registry(NavCamera.API, NavCamera.MODEL)
    module.add_model_from_registry(SimBase.API, SimBase.MODEL)
    module.add_model_from_registry(ShmPointCloud.API, ShmPointCloud.MODEL)
    module.add_model_from_registry(RPLidarShm.API, RPLidarShm.MODEL)
    module.add_model_from_registry(WitImu.API, WitImu.MODEL)
    module.add_model_from_registry(ExploreService.API, ExploreService.MODEL)
    module.add_model_from_registry(ExploreView.API, ExploreView.MODEL)
    await module.start()


if __name__ == "__main__":
    asyncio.run(main())
