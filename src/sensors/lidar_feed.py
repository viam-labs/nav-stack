"""Point clouds builtin SLAM read over gRPC, for navigation in the same process.

SLAM and navigation read the same lidars. On G2-Genie (two Livox lidars,
2026-12-08) each kept reads of both going, so four 120-235 KB clouds crossed
gRPC every ~0.15 s, and the module's event loop, which also runs the odometry
sampler and Base.SetVelocity, decoded them: odometry fell to about 10 readings
a second with the robot parked. Navigation now decodes what SLAM read while it
is fresh, and reads a lidar itself only when SLAM is not reading it.

Frames are keyed by the lidar's camera name and kept only as the newest one.
"""

from __future__ import annotations

import threading
from typing import Optional, Tuple

_lock = threading.Lock()
_frames: dict[str, Tuple[bytes, float, int]] = {}
_seq = 0


def publish(name: str, raw: bytes, sent: float) -> None:
    """The cloud read from lidar ``name``, its read sent at monotonic ``sent``."""
    global _seq
    with _lock:
        _seq += 1
        _frames[str(name)] = (bytes(raw), float(sent), _seq)


def latest(name: str) -> Optional[Tuple[bytes, float, int]]:
    """``(raw PCD, sent, sequence)`` of the newest cloud from ``name``, if any."""
    with _lock:
        return _frames.get(str(name))


def clear() -> None:
    with _lock:
        _frames.clear()
