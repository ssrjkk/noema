"""Conditional responses for the public liveness endpoint only."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response as StarResponse

if TYPE_CHECKING:
    from fastapi import Request, Response


class CacheControlMiddleware(BaseHTTPMiddleware):
    """Never advertise protected or tenant-dependent responses as shared-cacheable."""

    CACHE_CONFIG: dict[str, int] = {"/health": 0}
    _PRIVATE_PATHS = frozenset(
        {"/admin/metrics", "/knowledge/stats", "/features", "/kernels", "/agents"}
    )

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        if request.method != "GET":
            return response

        path = request.url.path
        if path.startswith("/api/v1/"):
            path = path.removeprefix("/api/v1")
        if any(
            path == prefix or path.startswith(prefix + "/") for prefix in self._PRIVATE_PATHS
        ) or (path.startswith("/health/") or request.url.path.startswith("/api/v1/health")):
            response.headers["Cache-Control"] = "private, no-store"
            return response

        if request.url.path not in self.CACHE_CONFIG or response.status_code != 200:
            return response
        if "set-cookie" in response.headers:
            response.headers["Cache-Control"] = "private, no-store"
            return response

        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is None:
            return response

        body = b"".join([chunk async for chunk in body_iterator])
        etag = f'"{hashlib.sha256(body).hexdigest()}"'
        headers = dict(response.headers)
        headers["cache-control"] = "private, max-age=0, must-revalidate"
        headers["etag"] = etag
        if request.headers.get("If-None-Match") == etag:
            headers.pop("content-length", None)
            return StarResponse(status_code=304, headers=headers)

        return StarResponse(
            content=body,
            status_code=response.status_code,
            headers=headers,
            background=response.background,
        )
