"""Builtin 2D occupancy SLAM (``slam_backend: builtin``).

The names load on first use: SLAM's own process imports the engine without
the host and the localize supervisor, which need the Viam SDK.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine import BuiltinSlamEngine
    from .host import BuiltinSlamHost
    from .localize_supervisor import LocalizeSupervisor

_EXPORTS = {
    "BuiltinSlamEngine": ".engine",
    "BuiltinSlamHost": ".host",
    "LocalizeSupervisor": ".localize_supervisor",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = ["BuiltinSlamEngine", "BuiltinSlamHost", "LocalizeSupervisor"]
