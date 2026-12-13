"""Cancellation Manager — graceful task cancellation with resource cleanup."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from noema.context import get_tenant_id
from noema.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Coroutine

log = get_logger(__name__)


class CancelledTaskError(Exception):
    """Raised when a task is cancelled by the user."""


class CancellationManager:
    """Manages asyncio tasks with support for external cancellation.

    Usage:
        mgr = CancellationManager()
        result = await mgr.execute_with_cancellation(task_id, engine.think(task))
        mgr.cancel(task_id)  # triggers CancelledError -> CancelledTaskError
    """

    def __init__(self) -> None:
        self._tasks: dict[tuple[str, str], asyncio.Task] = {}

    async def execute_with_cancellation(self, task_id: str, coro: Coroutine[Any, Any, Any]) -> Any:
        key = (get_tenant_id(), task_id)
        if key in self._tasks:
            coro.close()
            raise RuntimeError(f"Task {task_id} already in progress")
        task = asyncio.create_task(coro, name=task_id)
        self._tasks[key] = task
        try:
            return await task
        except asyncio.CancelledError:
            log.info("task_cancelled_by_user", task_id=task_id)
            raise CancelledTaskError(f"Task {task_id} was cancelled") from None
        finally:
            self._tasks.pop(key, None)

    def cancel(self, task_id: str) -> bool:
        task = self._tasks.get((get_tenant_id(), task_id))
        if task and not task.done():
            task.cancel()
            log.info("cancel_requested", task_id=task_id)
            return True
        return False

    def get_active(self) -> list[str]:
        tenant = get_tenant_id()
        return [task_id for owner, task_id in self._tasks if owner == tenant]

    def cancel_all(self) -> int:
        count = 0
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
                count += 1
        return count
