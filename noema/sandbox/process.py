"""Bounded subprocess output collection for sandbox execution."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING

from noema.logging import get_logger

if TYPE_CHECKING:
    from asyncio import StreamReader
    from asyncio.subprocess import Process

log = get_logger(__name__)

MAX_STREAM_BYTES = 1_048_576


class OutputLimitExceededError(RuntimeError):
    """A subprocess exceeded the permitted captured output."""


async def _read_bounded(stream: StreamReader, limit: int) -> bytes:
    data = bytearray()
    while chunk := await stream.read(65536):
        if len(data) + len(chunk) > limit:
            raise OutputLimitExceededError("Subprocess output limit exceeded")
        data.extend(chunk)
    return bytes(data)


async def collect_output(proc: Process, limit: int = MAX_STREAM_BYTES) -> tuple[bytes, bytes]:
    """Drain stdout and stderr concurrently; never accumulate unlimited output.

    On timeout, overflow or cancellation, the caller owns process termination.
    """
    if limit < 1:
        raise ValueError("Output limit must be positive")
    if proc.stdout is None or proc.stderr is None:
        raise ValueError("Subprocess output pipes required")

    stdout = asyncio.create_task(_read_bounded(proc.stdout, limit))
    stderr = asyncio.create_task(_read_bounded(proc.stderr, limit))
    try:
        out, err = await asyncio.gather(stdout, stderr)
        await proc.wait()
        return out, err
    finally:
        for task in (stdout, stderr):
            if not task.done():
                task.cancel()
        await asyncio.gather(stdout, stderr, return_exceptions=True)


async def stop_docker_container(proc: Process, name: str) -> None:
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
