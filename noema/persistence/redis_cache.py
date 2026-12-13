"""Redis-backed cache with in-memory fallback — for K8s scaling."""

from __future__ import annotations

import contextlib
import json
import time
from typing import Any, cast

from noema.cache import CacheEntry, SemanticCache
from noema.context import get_tenant_id
from noema.logging import get_logger

log = get_logger(__name__)


class RedisBackedCache(SemanticCache):
    """SemanticCache with Redis backend for cross-pod cache sharing.

    Falls back to in-memory when Redis is unavailable.
    """

    def __init__(
        self,
        max_size: int = 500,
        similarity_threshold: float = 0.92,
        tenant_id: str = "default",
        redis_url: str = "",
        redis_prefix: str = "noema:cache:",
    ) -> None:
        super().__init__(max_size=max_size, similarity_threshold=similarity_threshold)
        self._redis_url = redis_url
        self._redis_prefix = redis_prefix
        self._redis: Any = None
        self.tenant_id = tenant_id
        self._try_connect()

    def _try_connect(self) -> None:
        if not self._redis_url:
            return
        try:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(self._redis_url, decode_responses=True)
            log.info("redis_cache_connected")
        except ImportError:
            log.warning("redis_cache_no_redis_driver")
        except Exception as e:
            log.warning("redis_cache_connect_failed", error=str(e))

    @property
    def is_distributed(self) -> bool:
        return self._redis is not None

    async def _redis_get(self, key: str) -> str | None:
        if not self._redis:
            return None
        try:
            value = await self._redis.get(self._redis_prefix + key)
            return cast("str | None", value)
        except Exception:
            return None

    async def _redis_set(self, key: str, value: str, ttl: int = 3600) -> None:
        if not self._redis:
            return
        with contextlib.suppress(Exception):
            await self._redis.setex(self._redis_prefix + key, ttl, value)

    def _effective_tenant(self, tenant_id: str) -> str:
        current = get_tenant_id()
        return tenant_id or (current if current != "default" else self.tenant_id)

    async def aget(
        self, messages: list[dict[str, str]], model: str, tenant_id: str = ""
    ) -> str | None:
        effective_tenant = self._effective_tenant(tenant_id)
        result = self.get(messages, model, tenant_id=effective_tenant)
        if result is not None:
            return result
        if self._redis:
            try:
                scope = self._scope(messages, model, effective_tenant, "")
                key = self._cache_key(messages, scope)
                cached = await self._redis_get(key)
                if cached:
                    entry = self._deserialize_entry(cached)
                    if (
                        entry.scope != scope
                        or entry.prompt_hash != key
                        or entry.model != model
                        or entry.expires_at <= time.time()
                    ):
                        return None
                    self._insert(key, entry)
                    return entry.response
            except Exception as e:
                log.debug("redis_cache_get_failed_falling_back_to_memory", error=str(e))
        return None

    async def aset(
        self,
        messages: list[dict[str, str]],
        response: str,
        model: str,
        tokens_used: int = 0,
        tenant_id: str = "",
        ttl: int = 3600,
    ) -> None:
        if ttl <= 0:
            return
        effective_tenant = self._effective_tenant(tenant_id)
        self.set(messages, response, model, tokens_used, tenant_id=effective_tenant, ttl=ttl)
        if self._redis:
            try:
                scope = self._scope(messages, model, effective_tenant, "")
                key = self._cache_key(messages, scope)
                entry = self._entries.get(key)
                if entry:
                    await self._redis_set(key, self._serialize_entry(entry), ttl=ttl)
            except Exception as e:
                log.debug("redis_cache_set_failed_keeping_memory_copy", error=str(e))

    def _serialize_entry(self, entry: Any) -> str:
        return json.dumps(
            {
                "prompt_hash": entry.prompt_hash,
                "response": entry.response,
                "model": entry.model,
                "tokens_used": entry.tokens_used,
                "timestamp": entry.timestamp,
                "scope": entry.scope,
                "expires_at": entry.expires_at,
                "hit_count": entry.hit_count,
                # Full embedding vector — truncating it silently broke
                # semantic similarity on redis hits (cosine ~0 vs local
                # full-dimension vectors).
                "embedding": list(entry.embedding or []),
            }
        )

    def _deserialize_entry(self, data: str) -> CacheEntry:
        d = json.loads(data)
        return CacheEntry(
            prompt_hash=d["prompt_hash"],
            response=d["response"],
            model=d["model"],
            tokens_used=d.get("tokens_used", 0),
            timestamp=d.get("timestamp", 0.0),
            scope=d.get("scope", ""),
            expires_at=d.get("expires_at", 0.0),
            hit_count=d.get("hit_count", 1),
            embedding=d.get("embedding") or [],
        )
