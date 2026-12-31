"""API key authentication middleware for FastAPI."""

from __future__ import annotations

import hashlib
import secrets
from typing import TYPE_CHECKING

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

from noema.config.settings import get_settings
from noema.context import reset_tenant_id, set_tenant_id

if TYPE_CHECKING:
    from fastapi import Request, Response

# Paths that NEVER require authentication
_PUBLIC_PATHS: frozenset[str] = frozenset(
    {
        "/",
        "/health",
        "/ready",
        "/docs",
        "/openapi.json",
        "/redoc",
    }
)


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """Validates API key from header on every request.

    Supports two modes:
    1. Single master key (settings.api.api_key) — all requests use tenant "default"
    2. Multi-tenant keys (settings.api.api_keys) — each key maps to a specific tenant_id

    Tenant keys cannot access administrative routes. A distinct master key
    can be configured alongside tenant keys. If both are empty, auth is disabled (dev mode).
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        settings = get_settings()

        # Public paths bypass auth
        if request.url.path in _PUBLIC_PATHS:
            return await call_next(request)

        # Extract key
        provided_key = request.headers.get(settings.api.api_key_header, "")

        # Multi-tenant mode: check api_keys list first
        if settings.api.api_keys:
            if not provided_key:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": "missing_api_key",
                        "message": f"Provide key via {settings.api.api_key_header} header",
                    },
                )

            # Find matching key binding
            tenant_id = None
            for binding in settings.api.api_keys:
                expected = binding.key.get_secret_value()
                if expected and secrets.compare_digest(provided_key.encode(), expected.encode()):
                    tenant_id = binding.tenant_id
                    break

            if tenant_id is not None:
                path = request.url.path.removeprefix("/api/v1")
                if path == "/admin" or path.startswith("/admin/"):
                    return JSONResponse(
                        status_code=403,
                        content={"error": "admin_required", "message": "Master API key required"},
                    )
                # The server and ARQ worker currently share mutable engine stores.
                # Do not let a tenant credential reach another tenant's memory or
                # global task/experiment/webhook state until engines are isolated.
                shared_prefixes = (
                    "/think",
                    "/tasks",
                    "/knowledge",
                    "/experiments",
                    "/webhooks",
                    "/grid",
                )
                if any(
                    path == prefix or path.startswith(prefix + "/") for prefix in shared_prefixes
                ):
                    return JSONResponse(
                        status_code=503,
                        content={
                            "error": "tenant_isolation_unavailable",
                            "message": "This operation requires an isolated Noema deployment",
                        },
                    )
                # Deny by default, including new routes until reviewed for isolation.
                if request.method != "GET" or path != "/features":
                    return JSONResponse(
                        status_code=403,
                        content={"error": "master_required", "message": "Master API key required"},
                    )
                request.state.authenticated_api_key_digest = hashlib.sha256(
                    provided_key.encode()
                ).hexdigest()
                token = set_tenant_id(tenant_id)
                try:
                    return await call_next(request)
                finally:
                    reset_tenant_id(token)

            master_key = settings.api.api_key.get_secret_value()
            if not master_key:
                return JSONResponse(
                    status_code=403,
                    content={"error": "invalid_api_key", "message": "API key is invalid"},
                )

        # Master key is also valid in multi-tenant mode if distinct from tenant keys.
        master_key = settings.api.api_key.get_secret_value()
        if master_key:
            if not provided_key:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": "missing_api_key",
                        "message": f"Provide key via {settings.api.api_key_header} header",
                    },
                )

            if not secrets.compare_digest(provided_key.encode(), master_key.encode()):
                return JSONResponse(
                    status_code=403,
                    content={"error": "invalid_api_key", "message": "API key is invalid"},
                )

            # Master key uses "default" tenant
            request.state.authenticated_api_key_digest = hashlib.sha256(
                provided_key.encode()
            ).hexdigest()
            token = set_tenant_id("default")
            try:
                response = await call_next(request)
                return response
            finally:
                reset_tenant_id(token)

        # Auth disabled (dev mode)
        return await call_next(request)
