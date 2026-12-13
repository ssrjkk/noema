"""Tenant isolation of cancellation and task discovery."""

import asyncio

import pytest

from noema.context import reset_tenant_id, set_tenant_id
from noema.resilience.cancellation import CancellationManager, CancelledTaskError


async def test_cancellation_is_scoped_to_tenant():
    manager = CancellationManager()
    started = asyncio.Event()

    async def work():
        started.set()
        await asyncio.Event().wait()

    token = set_tenant_id("tenant-a")
    try:
        task = asyncio.create_task(manager.execute_with_cancellation("task", work()))
        await started.wait()
        other = set_tenant_id("tenant-b")
        try:
            assert manager.get_active() == []
            assert not manager.cancel("task")
        finally:
            reset_tenant_id(other)
        assert manager.get_active() == ["task"]
        assert manager.cancel("task")
        with pytest.raises(CancelledTaskError):
            await task
        assert manager.get_active() == []
    finally:
        reset_tenant_id(token)
