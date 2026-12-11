"""Navigation package: stores, localize, motion, planning, control, io.

Public surface matches the former ``nav_builtin`` re-exports so models can
``from ..nav import BuiltinNavHost, ViamWorldIO, …``.

The names load on first use. Importing any part of the package, such as
``nav.stores.maps``, used to load all of navigation and the Viam SDK with it.
SLAM's own process needs the map store and none of the rest.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .control.host import BuiltinNavHost, make_builtin_navigator
    from .control.navigator import BuiltinNavigator
    from .io.viam_io import (
        ViamWorldIO,
        get_grid_response_to_map,
        map_dict_to_get_grid,
    )
    from .io.viz_store import NavVizStore
    from .io.world_io import WorldIO
    from .types import NavStatus, OccupancyGrid, Path2D, PlanResult, Pose2D

_EXPORTS = {
    "BuiltinNavHost": ".control.host",
    "make_builtin_navigator": ".control.host",
    "BuiltinNavigator": ".control.navigator",
    "ViamWorldIO": ".io.viam_io",
    "get_grid_response_to_map": ".io.viam_io",
    "map_dict_to_get_grid": ".io.viam_io",
    "NavVizStore": ".io.viz_store",
    "WorldIO": ".io.world_io",
    "NavStatus": ".types",
    "OccupancyGrid": ".types",
    "Path2D": ".types",
    "PlanResult": ".types",
    "Pose2D": ".types",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "BuiltinNavHost",
    "BuiltinNavigator",
    "NavStatus",
    "NavVizStore",
    "OccupancyGrid",
    "Path2D",
    "PlanResult",
    "Pose2D",
    "ViamWorldIO",
    "WorldIO",
    "map_dict_to_get_grid",
    "get_grid_response_to_map",
    "make_builtin_navigator",
]
