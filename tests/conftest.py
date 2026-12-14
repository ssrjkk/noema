"""Pytest plugin: chaos mode for fail-closed verification.

``--chaos`` mutates the process environment for tests marked ``chaos``: it
wipes every ``NOEMA_*`` and proxy variable and injects a poison override
(``NOEMA_API__HOST=chaos-broken-host``), then restores the original
environment afterwards. Tests marked ``chaos`` must be written so their
assertions hold in both modes: with ``--chaos`` they verify the framework
fails closed under hostile configuration, without it they are ordinary
deterministic tests.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--chaos",
        action="store_true",
        default=False,
        help="mutate the environment for chaos-marked tests (fail-closed verification)",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "chaos: fail-closed verification under hostile environment mutation (--chaos)",
    )
    config.addinivalue_line(
        "markers",
        "docker: needs a live Docker daemon and the sandbox image (skipped without them)",
    )


@pytest.fixture(autouse=True)
def _clear_global_cache() -> Iterator[None]:
    """Drop the global semantic cache before each test.

    The cache is a process-wide singleton keyed on exact prompt hashes; an
    earlier test can otherwise poison a later one with a stale response.
    """
    from noema import cache

    # Clearing test state must not instantiate the optional embedding model.
    existing_cache = cache._cache
    if existing_cache is not None:
        existing_cache.clear()
    yield


@pytest.fixture
def chaotic_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wipe NOEMA_*/proxy vars and poison one override; restore afterwards."""
    # Rebuilding the full environment loses inherited empty values on Windows,
    # including GIT_CONFIG_VALUE_* needed by subsequent Git subprocesses.
    if request.config.getoption("--chaos"):
        for key in list(os.environ):
            if key.startswith("NOEMA_") or "PROXY" in key.upper():
                monkeypatch.delenv(key)
        monkeypatch.setenv("NOEMA_API__HOST", "chaos-broken-host")
