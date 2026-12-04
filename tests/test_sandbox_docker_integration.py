"""Real-Docker execution of the plugin sandbox.

Needs a daemon and the sandbox image, so every other machine skips it; the
`sandbox-e2e` job in ``.github/workflows/ci.yml`` builds the image so this
actually runs somewhere. The daemon-free invariants live in
``test_sandbox_docker_contract.py``.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from noema.config.settings import get_settings
from noema.sandbox.docker import PluginSandbox, SandboxConfig

_OK_PLUGIN = "def main():\n    return 'ok'\n"

_ESCAPE_PLUGIN = """
def main():
    for target in ("/etc/noema-probe.txt", "/workspace/plugin.py"):
        try:
            with open(target, "w") as handle:
                handle.write("x")
        except OSError as exc:
            continue
        return f"WROTE {target}"
    return "all writes refused"
"""

_NETWORK_PLUGIN = """
import socket

def main():
    try:
        socket.create_connection(("pypi.org", 443), timeout=5)
    except OSError as exc:
        return f"blocked: {type(exc).__name__}"
    return "NETWORK REACHABLE"
"""


def _image() -> str:
    return get_settings().sandbox.docker_image


def _docker_ready(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(
        not _docker_ready(_image()),
        reason=f"needs a Docker daemon and the image {_image()}",
    ),
]


def _sandbox(**overrides: object) -> PluginSandbox:
    cfg = SandboxConfig(image=_image(), **overrides)  # type: ignore[arg-type]
    return PluginSandbox(config=cfg)


async def test_successful_plugin_round_trip() -> None:
    result = await _sandbox().execute_plugin(_OK_PLUGIN)
    assert result.error == ""
    assert result.success is True, f"plugin never ran: {result.error}"
    assert result.output == "ok"


async def test_input_data_reaches_the_entry_point() -> None:
    result = await _sandbox().execute_plugin(
        "def main(x=0):\n    return x * 2\n", input_data={"x": 21}
    )
    assert result.success is True, result.error
    assert result.output == "42"


async def test_plugin_exception_is_reported_not_swallowed() -> None:
    result = await _sandbox().execute_plugin("def main():\n    raise ValueError('boom')\n")
    assert result.success is False
    assert "ValueError" in result.error
    assert "boom" in result.error


async def test_writes_outside_the_mounts_are_refused() -> None:
    result = await _sandbox().execute_plugin(_ESCAPE_PLUGIN)
    assert result.success is True, result.error
    assert result.output == "all writes refused"


async def test_network_is_blocked_when_disabled() -> None:
    result = await _sandbox(network_disabled=True).execute_plugin(_NETWORK_PLUGIN)
    assert result.success is True, result.error
    assert result.output.startswith("blocked:"), result.output
