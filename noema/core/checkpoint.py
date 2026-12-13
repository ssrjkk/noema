"""DAG Checkpointing — persisting CoT progress for resumable execution."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from noema.logging import get_logger
from noema.utils.atomic_io import atomic_write_json

log = get_logger(__name__)


@dataclass
class DAGCheckpoint:
    task_id: str = ""
    tenant_id: str = ""
    session_id: str = ""
    attempt: int = 1
    completed_steps: list[str] = field(default_factory=list)
    step_results: dict[str, str] = field(default_factory=dict)
    token_budget_used: int = 0
    context: dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0


class CheckpointStore:
    """Saves/loads DAG checkpoints for resumable execution.

    Uses file-based storage by default; Redis backend for distributed mode.
    """

    def __init__(self, persist_dir: str = ".noema/checkpoints", redis_url: str = "") -> None:
        self._dir = Path(persist_dir)
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("checkpoint_dir_failed", path=persist_dir, error=str(e))
        self._redis_url = redis_url
        self._redis: Any = None
        self._try_connect()

    def _try_connect(self) -> None:
        if not self._redis_url:
            return
        try:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(self._redis_url, decode_responses=True)
        except Exception as e:
            log.warning("checkpoint_redis_failed", error=str(e))

    def _checkpoint_key(self, task_id: str, tenant_id: str) -> str:
        return f"noema:ckpt:v2:{self._identity(task_id, tenant_id)}"

    @staticmethod
    def _safe_name(value: str) -> str:
        """Keep only filesystem-safe characters; separators could escape the dir."""
        value = re.sub(r"[^A-Za-z0-9_.-]", "_", value)
        value = value.strip("._")
        return value or "unknown"

    @staticmethod
    def _identity(task_id: str, tenant_id: str) -> str:
        payload = json.dumps([tenant_id, task_id], ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _file_path(self, task_id: str, tenant_id: str) -> Path:
        return self._dir / f"v2-{self._identity(task_id, tenant_id)}.json"

    def _legacy_path(self, task_id: str, tenant_id: str) -> Path:
        return self._dir / f"{self._safe_name(tenant_id)}__{self._safe_name(task_id)}.json"

    async def save(self, cp: DAGCheckpoint) -> None:
        data = {
            "task_id": cp.task_id,
            "tenant_id": cp.tenant_id,
            "session_id": cp.session_id,
            "attempt": cp.attempt,
            "completed_steps": cp.completed_steps,
            "step_results": cp.step_results,
            "token_budget_used": cp.token_budget_used,
            "context": {k: _safe_str(v, 500) for k, v in cp.context.items()},
            "timestamp": time.time(),
        }
        path = self._file_path(cp.task_id, cp.tenant_id)
        await asyncio.to_thread(atomic_write_json, path, data, backup=False)
        log.debug("checkpoint_saved", task=cp.task_id, steps=len(cp.completed_steps))

    async def load(self, task_id: str, tenant_id: str) -> DAGCheckpoint | None:
        path = self._file_path(task_id, tenant_id)
        try:
            text = await asyncio.to_thread(_read_text_if_exists, path)
            if text is None:
                text = await asyncio.to_thread(
                    _read_text_if_exists, self._legacy_path(task_id, tenant_id)
                )
            if text is None:
                return None
            data = json.loads(text)
            if not isinstance(data, dict) or (data.get("task_id"), data.get("tenant_id")) != (
                task_id,
                tenant_id,
            ):
                log.warning("checkpoint_identity_mismatch")
                return None
            return DAGCheckpoint(
                task_id=data["task_id"],
                tenant_id=data.get("tenant_id", tenant_id),
                session_id=data.get("session_id", ""),
                attempt=data.get("attempt", 1),
                completed_steps=data.get("completed_steps", []),
                step_results=data.get("step_results", {}),
                token_budget_used=data.get("token_budget_used", 0),
                context=data.get("context", {}),
                timestamp=data.get("timestamp", 0.0),
            )
        except (KeyError, json.JSONDecodeError, OSError) as e:
            log.warning("checkpoint_load_failed", task=task_id, error=str(e))
            return None

    async def delete(self, task_id: str, tenant_id: str) -> None:
        path = self._file_path(task_id, tenant_id)
        try:
            await asyncio.to_thread(_unlink_if_exists, path)
            legacy = self._legacy_path(task_id, tenant_id)
            old = await asyncio.to_thread(_read_text_if_exists, legacy)
            if old is not None:
                try:
                    data = json.loads(old)
                    if isinstance(data, dict) and (data.get("task_id"), data.get("tenant_id")) == (
                        task_id,
                        tenant_id,
                    ):
                        await asyncio.to_thread(_unlink_if_exists, legacy)
                except ValueError:
                    log.warning("legacy_checkpoint_invalid")
        except OSError as e:
            log.warning("checkpoint_delete_failed", task=task_id, error=str(e))

    async def has_checkpoint(self, task_id: str, tenant_id: str) -> bool:
        return await self.load(task_id, tenant_id) is not None


def _read_text_if_exists(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _unlink_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def _safe_str(v: Any, max_len: int = 500) -> str:
    try:
        s = str(v)
        return s[:max_len]
    except Exception:
        return f"<error: {type(v).__name__}>"
