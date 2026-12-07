"""The module's connection to viam-server is not dropped by a missed SDK ping.

G2-Genie (2026-12-07): SLAM's numeric work starved the module's event loop, the
SDK's 1 s connection check missed three times, closed the channel under a
Base.SetVelocity, and the chassis drove on for 1.3 s with nothing steering.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from viam.module.module import Module

from src.main import NavStackModule, stop_parent_connection_check


def test_the_check_task_is_cancelled_once():
    async def go():
        async def forever():
            await asyncio.sleep(3600)

        task = asyncio.create_task(forever())
        parent = SimpleNamespace(_check_connection_task=task)
        assert stop_parent_connection_check(parent) is True
        await asyncio.sleep(0)
        assert task.cancelled()
        # Already stopped, or no such task (another SDK): nothing to do.
        assert stop_parent_connection_check(parent) is False
        assert stop_parent_connection_check(SimpleNamespace()) is False

    asyncio.run(go())


def test_the_module_stops_the_check_after_connecting(monkeypatch):
    async def go():
        async def forever():
            await asyncio.sleep(3600)

        task = asyncio.create_task(forever())

        async def connect(self):
            self.parent = SimpleNamespace(_check_connection_task=task)

        monkeypatch.setattr(Module, "_connect_to_parent", connect)
        module = NavStackModule.__new__(NavStackModule)
        module.logger = SimpleNamespace(info=lambda *a, **k: None)
        await module._connect_to_parent()
        await asyncio.sleep(0)
        assert task.cancelled()

    asyncio.run(go())
