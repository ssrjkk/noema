"""Mount and network contracts for ``noema.sandbox.docker`` — no Docker daemon needed.

The plugin dir is mounted read-only on purpose, so the runner must never be told
to write its result there. These tests keep three things that used to drift
apart in sync: the paths the generated runner opens for writing, the ``-v``
modes on the ``docker run`` argv, and the host-side path the parent reads back.
"""

from __future__ import annotations

import ast
import os
import sysconfig
from pathlib import Path
from typing import Any

import pytest

from noema.sandbox.docker import PluginSandbox, SandboxConfig, _uid_flags

Mount = tuple[str, str, str]


@pytest.fixture(autouse=True)
def _mock_output_collection(monkeypatch):
    async def collect(proc):
        return await proc.communicate()

    monkeypatch.setattr("noema.sandbox.docker.collect_output", collect)


class _NullProc:
    """A container that ran, printed nothing and wrote nothing."""

    returncode = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return b"", b""

    def kill(self) -> None:
        return None

    async def wait(self) -> int:
        return 0


class _Recorder:
    def __init__(self) -> None:
        self.cmd: list[str] = []

    async def __call__(self, *args: str, **kwargs: Any) -> _NullProc:
        self.cmd = list(args)
        return _NullProc()


def _mounts(cmd: list[str]) -> list[Mount]:
    """Every ``-v=host:container:mode`` entry as (host, container, mode).

    Split from the right: a Windows host path carries its own colon
    (``C:\\Users\\...``), while the container side always starts with ``/``.
    """
    mounts: list[Mount] = []
    for arg in cmd:
        if not arg.startswith("-v="):
            continue
        body = arg[3:]
        mode = "rw"
        if body.endswith(":ro"):
            body, mode = body[:-3], "ro"
        elif body.endswith(":rw"):
            body, mode = body[:-3], "rw"
        idx = body.rfind(":/")
        if idx == -1:
            continue
        mounts.append((body[:idx], body[idx + 1 :], mode))
    return mounts


def _mount_for(path: str, mounts: list[Mount]) -> Mount | None:
    """The mount whose container path is the longest prefix of ``path``."""
    best: Mount | None = None
    for mount in mounts:
        container = mount[1].rstrip("/")
        covers = path == container or path.startswith(f"{container}/")
        if covers and (best is None or len(container) > len(best[1].rstrip("/"))):
            best = mount
    return best


def _write_targets(runner_path: Path) -> list[str]:
    """Container paths the generated runner opens for writing."""
    tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    consts = {
        node.targets[0].id: node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }

    targets: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "open" or len(node.args) < 2:
            continue
        mode = node.args[1]
        if not (isinstance(mode, ast.Constant) and "w" in str(mode.value)):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant):
            targets.append(str(arg.value))
        elif isinstance(arg, ast.Name) and arg.id in consts:
            targets.append(str(consts[arg.id]))
    return targets


async def _capture(tmp_path: Path, config: SandboxConfig | None = None) -> tuple[list[str], Path]:
    """Build the real argv + runner for a trivial plugin, without a daemon."""
    sandbox = PluginSandbox(config=config) if config else PluginSandbox()
    sandbox._write_plugin(tmp_path, "def main():\n    return 'ok'\n", "main", None)  # noqa: SLF001
    recorder = _Recorder()
    await _run_container(sandbox, tmp_path, recorder)
    return recorder.cmd, tmp_path / "runner.py"


async def _run_container(sandbox: PluginSandbox, plugin_dir: Path, recorder: _Recorder) -> None:
    import asyncio

    original = asyncio.create_subprocess_exec
    asyncio.create_subprocess_exec = recorder  # type: ignore[assignment]
    try:
        await sandbox._run_container(plugin_dir, {})  # noqa: SLF001
    finally:
        asyncio.create_subprocess_exec = original  # type: ignore[assignment]


async def test_runner_writes_only_into_writable_mounts(tmp_path: Path) -> None:
    cmd, runner = await _capture(tmp_path)
    targets = _write_targets(runner)
    assert targets, "the runner opens nothing for writing — this scan is blind"

    mounts = _mounts(cmd)
    for target in targets:
        mount = _mount_for(target, mounts)
        assert mount is not None, f"{target} is written outside every bind mount"
        assert mount[2] != "ro", (
            f"runner writes {target} but {mount[1]} is mounted read-only: "
            "the container dies with OSError(30) and the host reads nothing back"
        )


async def test_host_reads_back_the_file_the_runner_writes(tmp_path: Path) -> None:
    """The parent must open the host side of the very mount the runner writes."""
    cmd, runner = await _capture(tmp_path)
    target = _write_targets(runner)[0]
    mount = _mount_for(target, _mounts(cmd))
    assert mount is not None, f"{target} has no mount to read back from"
    host, container, _mode = mount
    expected = Path(host) / Path(target).relative_to(container)

    payload = {"success": True, "output": "ok"}
    expected.parent.mkdir(parents=True, exist_ok=True)
    expected.write_text('{"success": true, "output": "ok"}', encoding="utf-8")

    sandbox = PluginSandbox()
    assert sandbox._read_result(tmp_path, b"") == payload  # noqa: SLF001


async def test_result_survives_a_missing_writable_mount(tmp_path: Path) -> None:
    """stdout is the second channel: an unmounted path is never a plugin failure."""
    payload = '{"success": true, "output": "ok"}'
    sandbox = PluginSandbox()
    stdout = f"noise\nNOEMA_SANDBOX_RESULT:{payload}\n".encode()
    recovered = sandbox._read_result(tmp_path, stdout)  # noqa: SLF001
    assert recovered is not None
    assert recovered["success"] is True
    assert recovered["output"] == "ok"


@pytest.mark.parametrize(("network_disabled", "expected"), [(True, "none"), (False, "bridge")])
async def test_network_flag_names_a_real_network(
    tmp_path: Path, network_disabled: bool, expected: str
) -> None:
    cmd, _runner = await _capture(tmp_path, SandboxConfig(network_disabled=network_disabled))
    flags = [arg for arg in cmd if arg.startswith("--network=")]
    assert flags == [f"--network={expected}"]
    assert not any(arg.endswith("=") for arg in cmd), "docker rejects an empty flag value"


async def test_isolation_flags_are_kept(tmp_path: Path) -> None:
    cmd, _runner = await _capture(tmp_path)
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert any(arg.startswith("--memory=") for arg in cmd)
    assert any(arg.startswith("--cpus=") for arg in cmd)
    assert any(arg.startswith("--tmpfs=/tmp") for arg in cmd)
    assert any(m[1] == "/workspace" and m[2] == "ro" for m in _mounts(cmd)), (
        "plugin code must stay immutable inside the container"
    )


@pytest.mark.parametrize(
    ("platform", "uid", "gid", "expected"),
    [
        ("linux-x86_64", 1001, 1002, ["-u", "1001:1002"]),
        ("linux-x86_64", 0, 0, []),
        ("win-amd64", 1001, 1002, []),
        ("darwin", 501, 20, []),
    ],
)
def test_container_identity_is_the_staging_dir_owner(platform, uid, gid, expected) -> None:
    """Cap-dropped root cannot read a ``0700`` mount, so the container needs the owner's uid.

    The image has no ``USER`` line and ``--cap-drop=ALL`` removes ``DAC_OVERRIDE``, which
    left the container as a uid the staging directory's own mode refused: real CI proved
    it as ``can't open file '/workspace/runner.py': [Errno 13] Permission denied`` for
    every plugin. Host root needs no flag because it already owns what it staged, and
    Docker Desktop maps ids on its own, so only a non-root Linux host names one.
    """
    assert _uid_flags(platform, uid, gid) == expected


async def test_staging_owner_identity_reaches_the_command(tmp_path: Path, monkeypatch) -> None:
    """A decision that never reaches the argv fixes nothing."""
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "linux-x86_64")
    staged = os.stat_result((0o040700, 0, 0, 1, 4321, 9999, 0, 0, 0, 0))
    monkeypatch.setattr(Path, "stat", lambda self, *_a, **_kw: staged)

    cmd, _runner = await _capture(tmp_path)

    assert "-u" in cmd, "the container is left as a uid that cannot open the read-only mount"
    assert cmd[cmd.index("-u") + 1] == "4321:9999"


async def test_extra_volumes_stay_read_only(tmp_path: Path) -> None:
    host = tmp_path / "extras"
    host.mkdir()
    sandbox = PluginSandbox(config=SandboxConfig(allowed_paths=[str(host)]))
    sandbox._write_plugin(tmp_path, "def main():\n    return 1\n", "main", None)  # noqa: SLF001
    recorder = _Recorder()
    await _run_container(sandbox, tmp_path, recorder)

    for mount in _mounts(recorder.cmd):
        if mount[0] == str(host):
            assert mount[2] == "ro"
