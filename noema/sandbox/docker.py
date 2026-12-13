"""Docker-based plugin sandbox for safe code execution."""

from __future__ import annotations

import asyncio
import contextlib
import json
import stat
import sysconfig
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from noema.config.settings import get_settings
from noema.logging import get_logger
from noema.sandbox.process import OutputLimitExceededError, collect_output

if TYPE_CHECKING:
    from asyncio.subprocess import Process

log = get_logger(__name__)

# The plugin dir is bind-mounted read-only at /workspace so plugin code and the
# runner cannot be tampered with from inside the container; results travel back
# through a separate writable bind mount. Container-side paths stay plain
# strings: pathlib would rewrite them with host separators on Windows.
_HOST_OUTPUT_DIR = "out"
_RESULT_FILENAME = "result.json"
_CONTAINER_WORKSPACE = "/workspace"
_CONTAINER_OUTPUT = "/output"
_CONTAINER_RESULT_PATH = f"{_CONTAINER_OUTPUT}/{_RESULT_FILENAME}"
_STDOUT_MARKER = "NOEMA_SANDBOX_RESULT:"
_MAX_RESULT_BYTES = 1_048_576


def _uid_flags(platform: str, uid: int, gid: int) -> list[str]:
    """``docker run`` arguments putting the container in the staging dir owner's shoes.

    The image has no ``USER`` line, so the container starts as uid 0, and
    ``--cap-drop=ALL`` takes ``DAC_OVERRIDE`` away from it — that root is still stopped
    by plain file modes. Linux passes those modes through a bind mount unchanged, so a
    ``tempfile`` directory (``0700``, owned by whoever runs noema) is unreadable inside
    the container: every plugin died with ``EACCES`` on ``/workspace/runner.py`` before
    any of its code ran. Naming the owner fixes that without widening a permission.
    Docker Desktop remaps ids on its own, and uid 0 already owns what a root host
    staged, so neither case needs the flag.
    """
    if not platform.startswith("linux") or uid == 0:
        return []
    return ["-u", f"{uid}:{gid}"]


@dataclass
class SandboxResult:
    """Result of sandboxed execution."""

    success: bool = False
    output: str = ""
    error: str = ""
    exit_code: int = -1
    duration_ms: float = 0.0
    timed_out: bool = False
    memory_used_mb: float = 0.0


@dataclass
class SandboxConfig:
    """Sandbox execution constraints."""

    image: str = "noema-sandbox:3.12"
    timeout: float = 60.0
    max_memory: str = "256m"
    max_cpus: float = 0.5
    network_disabled: bool = True
    network: str = "bridge"
    read_only_root: bool = True
    tmpfs_size: str = "128m"
    allowed_paths: list[str] = field(default_factory=list)


class PluginSandbox:
    """Executes plugin code in a Docker container with strict resource limits.

    Security model:
    - No network access (unless explicitly allowed)
    - Read-only root filesystem
    - Memory + CPU limits
    - Execution timeout
    - No access to host filesystem (except the mounted plugin dir, read-only,
      plus its empty ``out/`` subdirectory mounted writable for the result)
    - Dropped all capabilities and bounded process count
    """

    def __init__(self, config: SandboxConfig | None = None) -> None:
        settings = get_settings()
        self.config = config or SandboxConfig(
            image=settings.sandbox.docker_image,
            timeout=settings.sandbox.timeout,
            max_memory=settings.sandbox.max_memory,
            max_cpus=settings.sandbox.max_cpus,
            network_disabled=settings.sandbox.network_disabled,
            read_only_root=settings.sandbox.read_only_root,
        )

    async def execute_plugin(
        self,
        plugin_code: str,
        entry_point: str = "main",
        input_data: dict[str, Any] | None = None,
        extra_volumes: dict[str, str] | None = None,
    ) -> SandboxResult:
        """Execute plugin code in a sandboxed Docker container.

        Args:
            plugin_code: Python source code to execute
            entry_point: Function name to call (default: main)
            input_data: JSON-serializable data passed to the entry point
            extra_volumes: Additional host:container volume mounts

        Returns:
            SandboxResult with output/error/status
        """
        t0 = time.monotonic()

        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir)
            self._write_plugin(plugin_dir, plugin_code, entry_point, input_data)
            result = await self._run_container(plugin_dir, extra_volumes or {})
            result.duration_ms = (time.monotonic() - t0) * 1000

            log.info(
                "sandbox_execution",
                success=result.success,
                exit_code=result.exit_code,
                duration_ms=round(result.duration_ms, 1),
                timed_out=result.timed_out,
            )
            return result

    async def execute_file(
        self,
        file_path: str | Path,
        entry_point: str = "main",
        input_data: dict[str, Any] | None = None,
    ) -> SandboxResult:
        """Execute a plugin file in the sandbox."""
        path = Path(file_path).resolve()
        if not path.is_file():
            return SandboxResult(
                success=False,
                error=f"File not found: {path}",
                exit_code=1,
            )

        code = path.read_text(encoding="utf-8")
        extra_volumes = {str(path.parent): "/workspace/mount:ro"}
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir)
            self._write_plugin(plugin_dir, code, entry_point, input_data)
            result = await self._run_container(plugin_dir, extra_volumes, allowed_host=path.parent)
        result.duration_ms = (time.monotonic() - t0) * 1000
        return result

    def _write_plugin(
        self,
        plugin_dir: Path,
        code: str,
        entry_point: str,
        input_data: dict[str, Any] | None,
    ) -> None:
        """Write plugin code and runner to temp directory."""
        # Plugin code
        (plugin_dir / "plugin.py").write_text(code, encoding="utf-8")

        if not entry_point.isidentifier():
            raise ValueError(f"Invalid entry_point: {entry_point}")
        runner = f"""#!/usr/bin/env python3
import json
import sys
import traceback

RESULT_PATH = "{_CONTAINER_RESULT_PATH}"
STDOUT_MARKER = "{_STDOUT_MARKER}"


def _emit(output):
    payload = json.dumps(output)
    # Primary channel: the writable /output bind mount the parent reads back.
    try:
        with open(RESULT_PATH, "w") as f:
            f.write(payload)
    except OSError:
        pass
    # Fallback channel: stdout, so a missing bind mount is never reported as a
    # failure of the plugin that ran perfectly.
    sys.stdout.write(STDOUT_MARKER + payload + "\\n")
    sys.stdout.flush()


try:
    from plugin import {entry_point}
except Exception as e:
    _emit({{
        "success": False,
        "error": f"{{type(e).__name__}}: {{e}}",
        "traceback": traceback.format_exc(),
    }})
    raise SystemExit(0)

input_data = None
try:
    with open("/workspace/input.json", "r") as f:
        input_data = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    pass

try:
    if input_data:
        result = {entry_point}(**input_data) if isinstance(input_data, dict) else {entry_point}(input_data)
    else:
        result = {entry_point}()

    output = {{"success": True, "output": str(result) if result is not None else ""}}
except Exception as e:
    output = {{"success": False, "error": f"{{type(e).__name__}}: {{e}}", "traceback": traceback.format_exc()}}

_emit(output)
"""

        (plugin_dir / "runner.py").write_text(runner, encoding="utf-8")

        # Input data
        input_file = plugin_dir / "input.json"
        input_file.write_text(json.dumps(input_data or {}), encoding="utf-8")

    def _validate_volumes(
        self, extra_volumes: dict[str, str], allowed_host: Path | None = None
    ) -> None:
        """Reject any volume whose host path is not explicitly allowed."""
        if not extra_volumes:
            return
        if allowed_host is not None:
            allowed_host = allowed_host.resolve()
        allowed = [Path(p).resolve() for p in self.config.allowed_paths]
        if allowed_host is None and not allowed:
            raise ValueError("extra_volumes are disabled: configure allowed_paths on SandboxConfig")
        for host in extra_volumes:
            resolved = Path(host).resolve()
            if allowed_host is not None and (
                resolved == allowed_host or allowed_host in resolved.parents
            ):
                continue
            if not any(resolved == base or base in resolved.parents for base in allowed):
                raise ValueError(f"Volume host path not allowed: {host}")

    @staticmethod
    def _parse_result(raw: bytes) -> dict[str, Any] | None:
        if len(raw) > _MAX_RESULT_BYTES:
            return None
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError, RecursionError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("success"), bool):
            return None
        if any(not isinstance(data.get(key, ""), str) for key in ("output", "error")):
            return None
        return data

    def _read_result(self, plugin_dir: Path, stdout: bytes) -> dict[str, Any] | None:
        """Read only bounded regular files; never follow container-created symlinks."""
        result_file = plugin_dir / _HOST_OUTPUT_DIR / _RESULT_FILENAME
        with contextlib.suppress(OSError):
            info = result_file.lstat()
            if stat.S_ISREG(info.st_mode) and info.st_size <= _MAX_RESULT_BYTES:
                with result_file.open("rb") as stream:
                    parsed = self._parse_result(stream.read(_MAX_RESULT_BYTES + 1))
                if parsed is not None:
                    return parsed

        marker = _STDOUT_MARKER.encode()
        for line in stdout.splitlines():
            if line.startswith(marker):
                parsed = self._parse_result(line[len(marker) :])
                if parsed is not None:
                    return parsed
        return None

    async def _stop_container(self, proc: Process, name: str) -> None:
        """Reap the CLI and explicitly request removal of its named container."""
        with contextlib.suppress(ProcessLookupError):
            if proc.returncode is None:
                proc.kill()
        try:
            async with asyncio.timeout(5):
                # The process was killed; drain only residual pipe data.
                await proc.communicate()
        except (OSError, TimeoutError):
            log.warning("sandbox_cli_cleanup_incomplete", container=name)

        try:
            cleanup = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                async with asyncio.timeout(10):
                    if await cleanup.wait() != 0:
                        log.warning("sandbox_container_removal_not_confirmed", container=name)
            finally:
                if cleanup.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        cleanup.kill()
                    async with asyncio.timeout(5):
                        await cleanup.wait()
        except (OSError, TimeoutError):
            log.warning("sandbox_container_removal_not_confirmed", container=name)

    async def _run_container(
        self,
        plugin_dir: Path,
        extra_volumes: dict[str, str],
        allowed_host: Path | None = None,
    ) -> SandboxResult:
        """Run the Docker container."""
        get_settings()

        self._validate_volumes(extra_volumes, allowed_host)
        (plugin_dir / _HOST_OUTPUT_DIR).mkdir(exist_ok=True)
        owner = plugin_dir.stat()

        name = f"noema-plugin-{uuid.uuid4().hex}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            *_uid_flags(sysconfig.get_platform(), owner.st_uid, owner.st_gid),
            f"--memory={self.config.max_memory}",
            f"--cpus={self.config.max_cpus}",
            f"--tmpfs=/tmp:size={self.config.tmpfs_size}",
            # Drop capabilities
            "--cap-drop=ALL",
            "--pids-limit=128",
            # No new privileges
            "--security-opt=no-new-privileges",
            # Volume mounts: the plugin dir is immutable, results travel back
            # through their own writable bind mount.
            f"-v={plugin_dir}:{_CONTAINER_WORKSPACE}:ro",
            f"-v={plugin_dir / _HOST_OUTPUT_DIR}:{_CONTAINER_OUTPUT}:rw",
        ]

        if self.config.read_only_root:
            cmd.append("--read-only")

        # An empty `--network=` aborts the container at the CLI, so the flag is
        # only emitted when a network is actually named.
        network = "none" if self.config.network_disabled else self.config.network
        if network:
            cmd.append(f"--network={network}")

        # Add extra volumes (always read-only)
        for host, container in extra_volumes.items():
            mount = f"-v={host}:{container}"
            if not mount.endswith(":ro"):
                mount += ":ro"
            cmd.append(mount)

        # Entry point
        cmd.extend(
            [
                self.config.image,
                "python",
                f"{_CONTAINER_WORKSPACE}/runner.py",
            ]
        )

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            completed = False
            try:
                stdout, stderr = await asyncio.wait_for(
                    collect_output(proc), timeout=self.config.timeout
                )
                completed = True
            except TimeoutError:
                return SandboxResult(
                    success=False,
                    error=f"Execution timed out after {self.config.timeout}s",
                    exit_code=-1,
                    timed_out=True,
                )
            except OutputLimitExceededError:
                return SandboxResult(success=False, error="Sandbox output limit exceeded")
            finally:
                if not completed:
                    await self._stop_container(proc, name)

            # Parse output
            output_data = self._read_result(plugin_dir, stdout)
            if output_data is not None:
                return SandboxResult(
                    success=proc.returncode == 0 and output_data.get("success", False),
                    output=output_data.get("output", ""),
                    error=output_data.get("error", ""),
                    exit_code=proc.returncode or 0,
                )

            return SandboxResult(
                success=False,
                output=stdout[:_MAX_RESULT_BYTES].decode(errors="replace"),
                error=stderr[:_MAX_RESULT_BYTES].decode(errors="replace")
                or "Sandbox did not produce a valid result",
                exit_code=proc.returncode or 0,
            )

        except FileNotFoundError:
            return SandboxResult(
                success=False,
                error="Docker not installed or not in PATH",
                exit_code=-1,
            )
        except Exception as exc:
            return SandboxResult(
                success=False,
                error=str(exc),
                exit_code=-1,
            )
