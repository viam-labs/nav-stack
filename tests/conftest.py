"""Shared test fixtures."""

from __future__ import annotations

import fcntl
import subprocess
from pathlib import Path

import pytest

_NATIVE = Path(__file__).resolve().parents[1] / "src" / "native"


def _build_native() -> None:
    """Compile nav-stack's C routines when the library is missing or older than a source.

    The tests then always run the C in this checkout. At import, because test
    modules load SLAM (and with it the library) while they are collected; the
    lock keeps parallel workers from all compiling at once. The name must
    match ``native.library_path()``, which this cannot import before building.
    """
    import hashlib
    import platform
    import sys
    import tempfile

    lib = _NATIVE / f"_native.{sys.platform}-{platform.machine().lower()}.so"
    sources = [*_NATIVE.glob("*.c"), *_NATIVE.glob("*.h"), _NATIVE / "build.sh"]
    key = hashlib.sha256(str(_NATIVE).encode()).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"nav-stack-native-{key}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        newest = max(p.stat().st_mtime for p in sources)
        if not lib.is_file() or lib.stat().st_mtime < newest:
            subprocess.run([str(_NATIVE / "build.sh")], check=True)


_build_native()


@pytest.fixture(autouse=True)
def _clear_lidar_feed():
    """Clouds one test's SLAM read must not reach another test's navigation."""
    from src.sensors import lidar_feed

    lidar_feed.clear()
    yield
    lidar_feed.clear()


@pytest.fixture(autouse=True)
def _maneuver_search_unhurried(monkeypatch):
    """A maneuver search finishes within one guard call, however slow the machine.

    On a robot a search gets 0.1 s per control tick and carries on in the
    next; a test that expects a plan from one call would then pass or fail
    with the runner's speed. Tests of that slicing set the budget themselves.
    """
    import math

    from src.nav.control.maneuver import ManeuverRunner

    monkeypatch.setattr(ManeuverRunner, "SEARCH_TICK_S", math.inf)
