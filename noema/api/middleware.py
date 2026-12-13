"""Request/response middleware: correlation ID, CORS, body size limit, timeout."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from starlette.datastructures import Headers
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

from noema.config.settings import get_settings
from noema.logging import get_logger, set_correlation_id

if TYPE_CHECKING:
    from fastapi import Request, Response
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = get_logger(__name__)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Injects correlation ID into every request context."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        cid = request.headers.get("X-Request-ID", uuid.uuid4().hex[:16])
        set_correlation_id(cid)
        request.state.correlation_id = cid

        response = await call_next(request)
        response.headers["X-Request-ID"] = cid
        return response


class RequestSizeLimitMiddleware:
    """Enforce the byte limit on actual ASGI body chunks, not only the header."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        settings = get_settings().api
        self._max_body = settings.max_request_body
        self._read_timeout = settings.request_timeout_seconds or 60.0

    def _too_large(self) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={
                "error": "payload_too_large",
                "message": f"Max body size: {self._max_body} bytes",
            },
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        lengths = Headers(scope=scope).getlist("content-length")
        declared: int | None = None
        if lengths:
            try:
                if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
                    raise ValueError("invalid content length")
                declared = int(lengths[0])
            except ValueError:
                response = JSONResponse(
                    status_code=400, content={"error": "invalid_content_length"}
                )
                await response(scope, receive, send)
                return
            if declared > self._max_body:
                await self._too_large()(scope, receive, send)
                return

        body = bytearray()
        try:
            async with asyncio.timeout(self._read_timeout):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > self._max_body:
                        await self._too_large()(scope, receive, send)
                        return
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        
        except TimeoutError:
            response = JSONResponse(status_code=408, content={"error": "request_body_timeout"})
            await response(scope, receive, send)
            return

        if declared is not None and declared != len(body):
            response = JSONResponse(status_code=400, content={"error": "invalid_content_length"})
            await response(scope, receive, send)
            return

        pending = True

        async def replay() -> Message:
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Adds standard security headers to every response."""

    _HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Cache-Control": "no-store, no-cache, must-revalidate",
    }

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        for key, val in self._HEADERS.items():
            response.headers[key] = val
        return response


class RequestTimeoutMiddleware(BaseHTTPMiddleware):
    """Fails closed with 504 when a request handler exceeds the configured duration.

    Streaming responses (SSE) return before the body streams, so they are
    naturally exempt from the wait; add a path to ``api.request_timeout_exempt``
    if a handler must never be interrupted. Setting ``api.request_timeout_seconds``
    to 0 disables the timeout entirely.
    """

    def __init__(self, app: Any) -> None:
        super().__init__(app)
        settings = get_settings().api
        self._timeout: float = settings.request_timeout_seconds
        self._exempt: tuple[str, ...] = tuple(settings.request_timeout_exempt)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if self._timeout <= 0 or request.url.path in self._exempt:
            return await call_next(request)
        try:
            return await asyncio.wait_for(call_next(request), timeout=self._timeout)
        except TimeoutError:
            log.warning("request_timeout", path=request.url.path, timeout=self._timeout)
            return JSONResponse(
                status_code=504,
                content={
                    "error": "request_timeout",
                    "message": f"Request handler exceeded {self._timeout:g}s",
                },
            )
