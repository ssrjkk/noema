"""Sliding-window rate limiter for FastAPI (Redis or in-memory fallback)."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import math
import time
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from redis.exceptions import WatchError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

from noema.config.settings import get_settings
from noema.logging import get_logger

if TYPE_CHECKING:
    from fastapi import Request, Response


log = get_logger(__name__)


def _ip_in_trusted(ip: str, trusted: list[str]) -> bool:
    """True if ``ip`` falls in any trusted proxy IP/CIDR range."""
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    for entry in trusted:
        try:
            if ipaddress.ip_address(entry) == address:
                return True
        except ValueError:
            pass
        try:
            if address in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue
    return False


class _SlidingWindowCounter:
    """In-memory sliding window counter per client key.

    For production with Redis, swap implementation to use sorted sets.
    This fallback is sufficient for single-process deployments.
    """

    def __init__(self, window_seconds: int = 60, max_requests: int = 60) -> None:
        self.window = window_seconds
        self.max_requests = max_requests
        self._hits: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()
        self._cleanup_task: asyncio.Task | None = None

    def _prune(self, key: str, now: float) -> None:
        cutoff = now - self.window
        hits = self._hits.get(key)
        if hits:
            self._hits[key] = [t for t in hits if t > cutoff]
            if not self._hits[key]:
                del self._hits[key]

    async def _periodic_cleanup(self) -> None:
        while True:
            await asyncio.sleep(self.window * 2)
            async with self._lock:
                now = time.monotonic()
                cutoff = now - self.window * 2
                stale_keys = [k for k, v in self._hits.items() if not v or max(v) < cutoff]
                for k in stale_keys:
                    del self._hits[k]

    def start_cleanup(self) -> None:
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._periodic_cleanup())

    def stop_cleanup(self) -> None:
        if self._cleanup_task:
            self._cleanup_task.cancel()
            self._cleanup_task = None

    async def allow(self, key: str) -> tuple[bool, dict[str, str]]:
        """Return (allowed, headers)."""
        async with self._lock:
            now = time.monotonic()
            self._prune(key, now)
            current = len(self._hits.get(key, []))

            remaining = max(0, self.max_requests - current)
            reset_at = math.ceil(time.time() + self.window)

            if current >= self.max_requests:
                hits = self._hits.get(key, [])
                retry_after = self.window - (now - hits[0]) if hits else self.window
                return False, {
                    "X-RateLimit-Limit": str(self.max_requests),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_at),
                    "Retry-After": str(max(1, math.ceil(retry_after))),
                }

            self._hits[key].append(now)
            return True, {
                "X-RateLimit-Limit": str(self.max_requests),
                "X-RateLimit-Remaining": str(remaining - 1),
                "X-RateLimit-Reset": str(reset_at),
            }


class _RedisSlidingWindowCounter:
    """Redis-backed sliding window counter for multi-worker deployments.

    Uses sorted sets with timestamps as scores. Automatically expires old entries.
    """

    def __init__(self, redis_url: str, window_seconds: int = 60, max_requests: int = 60) -> None:
        self.redis_url = redis_url
        self.window = window_seconds
        self.max_requests = max_requests
        self._redis: Any = None
        self._fallback = _SlidingWindowCounter(
            window_seconds=window_seconds, max_requests=max_requests
        )
        self._fallback_active = False

    async def _ensure_redis(self) -> Any:
        if self._redis is None:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(
                self.redis_url, decode_responses=True, socket_timeout=5.0
            )
        return self._redis

    def start_cleanup(self) -> None:
        self._fallback.start_cleanup()

    async def allow(self, key: str) -> tuple[bool, dict[str, str]]:
        """Atomically prune, count and admit across workers using WATCH/MULTI."""
        redis_key = f"ratelimit:{key}"
        try:
            redis = await self._ensure_redis()
            for _ in range(32):
                try:
                    async with redis.pipeline(transaction=True) as pipe:
                        await pipe.watch(redis_key)
                        seconds, micros = await pipe.time()
                        now = seconds + micros / 1_000_000
                        cutoff = now - self.window
                        current = await pipe.zcount(redis_key, f"({cutoff}", "+inf")
                        oldest = await pipe.zrangebyscore(
                            redis_key, f"({cutoff}", "+inf", start=0, num=1, withscores=True
                        )
                        allowed = current < self.max_requests
                        pipe.multi()
                        pipe.zremrangebyscore(redis_key, "-inf", cutoff)
                        if allowed:
                            pipe.zadd(redis_key, {uuid.uuid4().hex: now})
                            pipe.expire(redis_key, self.window * 2)
                        await pipe.execute()
                        self._fallback_active = False
                        reset = (oldest[0][1] if oldest else now) + self.window
                        headers = {
                            "X-RateLimit-Limit": str(self.max_requests),
                            "X-RateLimit-Remaining": str(max(0, self.max_requests - current - 1)),
                            "X-RateLimit-Reset": str(math.ceil(reset)),
                        }
                        if not allowed:
                            headers["Retry-After"] = str(max(1, math.ceil(reset - now)))
                        return allowed, headers
                except WatchError:
                    await asyncio.sleep(0)
            # Contention must never grant a request using an independent local counter.
            return False, {
                "X-RateLimit-Limit": str(self.max_requests),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(math.ceil(time.time() + 1)),
                "Retry-After": "1",
            }
        except Exception as exc:
            if not self._fallback_active:
                log.warning("rate_limit_redis_unavailable", error_type=type(exc).__name__)
            self._fallback_active = True
            return await self._fallback.allow(key)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window rate limiter.

    Client is identified by API key header or IP address.
    Uses Redis for multi-worker deployments, falls back to in-memory for single-process.
    """

    _PUBLIC_PATHS: frozenset[str] = frozenset(
        {"/", "/health", "/ready", "/docs", "/openapi.json", "/redoc"}
    )

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        settings = get_settings()
        self._enabled = settings.api.rate_limit_enabled
        self._key_header = settings.api.api_key_header
        self._trusted_proxies = list(settings.api.trusted_proxies)

        # Use Redis if available, otherwise in-memory
        redis_url = settings.redis.url
        if redis_url:
            self._limiter: _SlidingWindowCounter | _RedisSlidingWindowCounter = (
                _RedisSlidingWindowCounter(
                    redis_url=redis_url,
                    window_seconds=60,
                    max_requests=settings.api.rate_limit_rpm,
                )
            )
        else:
            self._limiter = _SlidingWindowCounter(
                window_seconds=60,
                max_requests=settings.api.rate_limit_rpm,
            )

    def _client_key(self, request: Request) -> str:
        """Extract client identifier: API key or peer IP.

        ``X-Forwarded-For`` is only trusted when the direct peer is a configured
        reverse proxy; otherwise a spoofed header could trivially bypass limits.
        """
        api_key = request.headers.get(self._key_header, "")
        if api_key:
            # Hash key to avoid storing raw secrets in memory. Полный дайест,
            # не усечённый: два разных ключа не должны попасть в один счётчик
            # из-за обрезки, иначе лимит одного клиента становится лимитом
            # другого. Это не хранение пароля — дайест только метка бакета.
            return "k:" + hashlib.sha256(api_key.encode()).hexdigest()
        peer = request.client.host if request.client else ""
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded and peer and _ip_in_trusted(peer, self._trusted_proxies):
            # Walk from the trusted edge; never trust an arbitrary leftmost value.
            for hop in reversed(forwarded.split(",")):
                hop = hop.strip()
                try:
                    address = str(ipaddress.ip_address(hop))
                except ValueError:
                    break
                if not _ip_in_trusted(address, self._trusted_proxies):
                    return "ip:" + address
        return "ip:" + (peer or "unknown")

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self._enabled:
            return await call_next(request)

        # Start cleanup for in-memory limiter (or Redis fallback)
        needs_cleanup = (
            isinstance(self._limiter, _SlidingWindowCounter) and self._limiter._cleanup_task is None
        ) or (
            isinstance(self._limiter, _RedisSlidingWindowCounter)
            and self._limiter._fallback._cleanup_task is None
        )
        if needs_cleanup:
            self._limiter.start_cleanup()

        if request.url.path in self._PUBLIC_PATHS:
            return await call_next(request)

        key = self._client_key(request)
        allowed, headers = await self._limiter.allow(key)

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limit_exceeded",
                    "message": f"Max {self._limiter.max_requests} requests per minute",
                },
                headers=headers,
            )

        response = await call_next(request)
        for h, v in headers.items():
            response.headers[h] = v
        return response
