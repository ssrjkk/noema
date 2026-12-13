"""Exercise bounded output with real subprocess pipes, without Docker."""

import asyncio
import sys

import pytest

from noema.sandbox.process import OutputLimitExceededError, collect_output


async def _spawn(code: str):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def test_collects_both_streams():
    proc = await _spawn("import sys; print('stdout'); print('stderr', file=sys.stderr)")
    stdout, stderr = await collect_output(proc)
    assert stdout in (b"stdout\n", b"stdout\r\n")
    assert stderr in (b"stderr\n", b"stderr\r\n")
    assert proc.returncode == 0


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
async def test_output_overflow_is_rejected(stream):
    proc = await _spawn(f"import sys; sys.{stream}.write('x' * 10000)")
    try:
        with pytest.raises(OutputLimitExceededError):
            await asyncio.wait_for(collect_output(proc, limit=1024), timeout=10)
    finally:
        if proc.returncode is None:
            proc.kill()
        await proc.communicate()


async def test_exact_limit_is_accepted():
    proc = await _spawn("import sys; sys.stdout.write('x' * 1024)")
    stdout, stderr = await collect_output(proc, limit=1024)
    assert stdout == b"x" * 1024
    assert stderr == b""
