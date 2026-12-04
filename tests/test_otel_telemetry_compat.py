"""Pin the fastapi/opentelemetry-api pair that the telemetry path can actually call.

``fastapi`` 0.165.1 builds its per-request telemetry logger in
``fastapi/telemetry/_asgi.py`` as
``_logs.get_logger("fastapi", __version__, config["logger_provider"], schema_url=...)``
-- three positional arguments. ``opentelemetry-api`` 1.46.0 (PyPI upload
2026-12-04T17:20:17Z) turned ``opentelemetry._logs`` into a deprecated alias of
``opentelemetry.logs``, whose public function is
``get_logger(name, *, version, schema_url, attributes, logger_provider)`` -- one
positional argument. fastapi declares ``opentelemetry-api>=1.44.0`` with no upper
bound and the repository has no lockfile, so the first install after that release
resolved 1.46.0 and every request through ``TestClient`` died: run 47388752173 ended
with ``126 failed, 2664 passed, 5 errors`` while run 47379342554, on sources that
differ only in workflow files and two extra tests, ended with ``2788 passed``.

The upper bound in ``pyproject.toml`` is the fix. This test calls the installed
function with the shape the installed fastapi uses, so it goes red on any environment
where that pair is incompatible again, whatever the two version numbers say.
"""

from __future__ import annotations

import warnings

import fastapi
import pytest


def test_fastapi_telemetry_logger_call_fits_installed_otel_api() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from opentelemetry import _logs

    try:
        _logs.get_logger(
            "fastapi", fastapi.__version__, None, schema_url="https://fastapi.tiangolo.com"
        )
    except TypeError as exc:
        pytest.fail(
            f"fastapi {fastapi.__version__} calls opentelemetry._logs.get_logger with three "
            f"positional arguments and the installed opentelemetry-api rejects them: {exc}. "
            "Keep the opentelemetry-api upper bound in pyproject.toml until fastapi adopts "
            "the keyword-only signature that opentelemetry-api 1.46.0 introduced."
        )
