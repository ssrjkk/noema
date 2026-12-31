"""Chaos: Circuit breaker — verify auto-recovery after failures."""

import asyncio
import contextlib

import pytest

from noema.resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitState,
)


class TestCircuitBreakerRecovery:
    async def test_circuit_opens_and_recovers(self):
        """Circuit breaker opens after N failures and recovers."""
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.1)

        async def failing_func():
            raise ValueError("simulated failure")

        async def succeeding_func():
            return "ok"

        # Exhaust failures → circuit opens
        for _ in range(3):
            with contextlib.suppress(ValueError):
                await cb.execute(failing_func)

        assert cb.state == CircuitState.OPEN, "Should be OPEN after 3 failures"

        # Circuit is OPEN — calls raise CircuitBreakerError immediately
        with pytest.raises(CircuitBreakerError):
            await cb.execute(failing_func)

        # Wait for recovery timeout (state property auto-transitions to HALF_OPEN)
        await asyncio.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN, "Should transition to HALF_OPEN"

        # Half-open succeeds → back to CLOSED
        result = await cb.execute(succeeding_func)
        assert result == "ok"
        assert cb.state == CircuitState.CLOSED, "Should return to CLOSED on success"

    async def test_circuit_stays_open_if_half_open_fails(self):
        """If half-open request fails, circuit stays OPEN."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)

        async def failing_func():
            raise ValueError("simulated failure")

        # Open the circuit
        for _ in range(2):
            with contextlib.suppress(ValueError):
                await cb.execute(failing_func)

        assert cb.state == CircuitState.OPEN

        # Wait for recovery → HALF_OPEN
        await asyncio.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN

        # Half-open attempt also fails → reopens (original exception propagates)
        with pytest.raises(ValueError):
            await cb.execute(failing_func)

        assert cb.state == CircuitState.OPEN, "Should stay OPEN if half-open fails"

    async def test_cancelled_probe_does_not_lock_half_open_circuit(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0)

        async def failed():
            raise ValueError("temporary failure")

        with pytest.raises(ValueError):
            await cb.execute(failed)

        started = asyncio.Event()

        async def probe():
            started.set()
            await asyncio.Event().wait()

        pending = asyncio.create_task(cb.execute(probe))
        await started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        async def healthy():
            return "ok"

        assert cb.state == CircuitState.HALF_OPEN
        assert await cb.execute(healthy) == "ok"
        assert cb.state == CircuitState.CLOSED

    async def test_nested_breaker_rejection_releases_probe(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0)

        async def failed():
            raise ValueError("temporary failure")

        with pytest.raises(ValueError):
            await cb.execute(failed)

        async def unavailable():
            raise CircuitBreakerError(0)

        with pytest.raises(CircuitBreakerError):
            await cb.execute(unavailable)

        async def healthy():
            return "ok"

        assert await cb.execute(healthy) == "ok"
        assert cb.state == CircuitState.CLOSED

    async def test_old_cancelled_probe_cannot_release_new_generation_slot(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0, half_open_max=2)

        async def failed():
            raise ValueError("temporary failure")

        async def pending_probe(started: asyncio.Event):
            started.set()
            await asyncio.Event().wait()

        async def healthy():
            return "ok"

        with pytest.raises(ValueError):
            await cb.execute(failed)
        old_started = asyncio.Event()
        old = asyncio.create_task(cb.execute(pending_probe, old_started))
        tasks = [old]
        try:
            await old_started.wait()
            with pytest.raises(ValueError):
                await cb.execute(failed)
            for _ in range(2):
                started = asyncio.Event()
                tasks.append(asyncio.create_task(cb.execute(pending_probe, started)))
                await started.wait()
            old.cancel()
            with pytest.raises(asyncio.CancelledError):
                await old
            with pytest.raises(CircuitBreakerError):
                await cb.execute(healthy)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        assert await cb.execute(healthy) == "ok"
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.parametrize("old_half_open", [False, True])
    @pytest.mark.parametrize("old_failed", [False, True])
    async def test_stale_outcome_cannot_change_new_recovery(self, old_half_open, old_failed):
        # A call admitted before the outage (or in an earlier recovery
        # generation) can complete after a new set of probes has started.
        max_probes = 2 if old_half_open else 1
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0, half_open_max=max_probes)

        async def failed():
            raise ValueError("temporary failure")

        async def healthy():
            return "ok"

        async def delayed(started, release, fail=False):
            started.set()
            await release.wait()
            if fail:
                raise ValueError("late failure")
            return "ok"

        if old_half_open:
            with pytest.raises(ValueError):
                await cb.execute(failed)
        old_started, old_release = asyncio.Event(), asyncio.Event()
        old = asyncio.create_task(cb.execute(delayed, old_started, old_release, old_failed))
        tasks = [old]
        releases = [old_release]
        try:
            await old_started.wait()
            with pytest.raises(ValueError):
                await cb.execute(failed)
            # Fill every slot in the newer half-open generation.
            for _ in range(max_probes):
                started, release = asyncio.Event(), asyncio.Event()
                releases.append(release)
                tasks.append(asyncio.create_task(cb.execute(delayed, started, release)))
                await started.wait()
            old_release.set()
            if old_failed:
                with pytest.raises(ValueError, match="late failure"):
                    await old
            else:
                assert await old == "ok"
            assert cb.state == CircuitState.HALF_OPEN
            with pytest.raises(CircuitBreakerError):
                await cb.execute(healthy)
        finally:
            for release in releases:
                release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert cb.state == CircuitState.CLOSED

    async def test_reset_discards_outcomes_from_before_reset(self):
        cb = CircuitBreaker(failure_threshold=1)
        started, release = asyncio.Event(), asyncio.Event()

        async def pending_failure():
            started.set()
            await release.wait()
            raise ValueError("late failure")

        task = asyncio.create_task(cb.execute(pending_failure))
        try:
            await started.wait()
            cb.reset()
            release.set()
            with pytest.raises(ValueError, match="late failure"):
                await task
            assert cb.state == CircuitState.CLOSED
            assert cb.stats()["failure_count"] == 0
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
