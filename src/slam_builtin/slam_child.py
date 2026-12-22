"""SLAM's own process: the engine, fed by the module (``process_host``).

Started by the module as ``python -m <package>.slam_child <fd>``, with one end
of a socket as file descriptor ``fd``. The module sends the engine's settings
first, then odometry, answers to the engine's requests for a scan, and the
calls it makes on the engine; poses, results, hook events and log lines go
back.

This module imports only what the engine needs. Started with
``multiprocessing``'s spawn, the process loaded the whole module again, the
Viam SDK and navigation included: 64 MB before it did anything, against 36.
``tests/test_slam_process.py`` checks it stays that way.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from typing import Any

from .. import runtime
from ..nav.stores.maps import MapStore
from .engine import BuiltinSlamEngine
from .fed_sensors import FedSensors
from .process_host import (
    ANCHOR_POLL_S,
    FORWARDED,
    SERVER_CALLS,
    portable,
    restore_scans,
)


class ChildServer:
    def __init__(self, conn, init: dict) -> None:
        self._conn = conn
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        # The engine asks whether navigation is driving; the module says.
        self._nav_active = False
        runtime.any_navigation_active = lambda: self._nav_active
        self.sensors = FedSensors()
        self.sensors.ask_with(lambda seq, age: self._send(("want_scan", seq, age)))
        self.engine = BuiltinSlamEngine(
            init["cfg"],
            self.sensors,
            MapStore(init["maps_dir"]),
            logger=self._log,
            rate_hz=float(init["rate_hz"]),
            match_period_s=float(init["match_period_s"]),
        )
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="slam-call")
        self._anchor_thread = threading.Thread(
            target=self._publish_anchor, name="slam-anchor", daemon=True
        )
        self._anchor_thread.start()
        self._send(("ready",))

    def _send(self, msg) -> None:
        with self._send_lock:
            self._conn.send(msg)

    def _log(self, msg: str) -> None:
        try:
            self._send(("log", str(msg)))
        except Exception:  # noqa: BLE001 - the module has gone
            pass

    def _publish_anchor(self) -> None:
        last = None
        while not self._stop.is_set():
            try:
                anchor = self.engine.pose_anchor()
                if anchor != last:
                    self._send(("anchor", anchor))
                    last = anchor
            except Exception:  # noqa: BLE001 - the module has gone
                return
            time.sleep(ANCHOR_POLL_S)

    def _set_hook(self, name: str, on: bool) -> None:
        setter = {
            "match_outcome": self.engine.set_match_outcome_hook,
            "keyframe": self.engine.set_keyframe_hook,
            "anchor_motion": self.engine.set_anchor_motion_hook,
        }[name]

        def forward(*args, _name=name) -> None:
            self._send(("event", _name, args))

        setter(forward if on else None)

    def _call(self, cid: int, name: str, args: tuple, kwargs: dict) -> None:
        try:
            if name == "_localization_map":
                (known,) = args
                ident, occ = self.engine.localization_map()
                value: Any = (ident, None if ident == known else occ)
            elif name in FORWARDED or name in SERVER_CALLS:
                value = getattr(self.engine, name)(*args, **kwargs)
                if name == "diagnostics":
                    value["slam_process"] = {
                        "pid": os.getpid(),
                        "scan_reads": self.sensors.scan_reads(),
                    }
            else:
                raise AttributeError(f"SLAM process has no call {name!r}")
            reply = ("ret", cid, True, value)
        except BaseException as exc:  # noqa: BLE001 - returned to the caller
            reply = ("ret", cid, False, portable(exc))
        try:
            self._send(reply)
        except Exception as exc:  # noqa: BLE001 - e.g. the result would not pickle
            self._send(("ret", cid, False, RuntimeError(f"{name}: {exc}")))

    def serve(self) -> None:
        conn = self._conn
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            if kind in ("feed", "scan"):
                payload = msg[-1]
                if "nav_active" in payload:
                    self._nav_active = bool(payload["nav_active"])
                if kind == "feed":
                    self.sensors.feed(payload)
                else:
                    restore_scans(payload)
                    self.sensors.answer(msg[1], msg[2], payload)
            elif kind == "call":
                self._pool.submit(self._call, *msg[1:])
            elif kind == "hook":
                self._set_hook(msg[1], bool(msg[2]))
            elif kind == "exit":
                break
        self._stop.set()
        try:
            self.engine.stop()
        except Exception:  # noqa: BLE001
            pass
        self._pool.shutdown(wait=False, cancel_futures=True)


def main(argv: list) -> int:
    conn = Connection(int(argv[1]))
    kind, init = conn.recv()
    if kind != "init":
        return 2
    ChildServer(conn, init).serve()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
