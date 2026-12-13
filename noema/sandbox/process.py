"""Bounded subprocess output collection for sandbox execution."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from asyncio import StreamReader
    from asyncio.subprocess import Process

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
