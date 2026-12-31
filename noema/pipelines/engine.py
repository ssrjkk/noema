"""Pipeline system — chains of kernels for processing."""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from noema.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from noema.core.types import Task

logger = get_logger(__name__)


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PipelineStep:
    """A pipeline step."""

    name: str
    kernel_name: str | None = None
    func: Callable[..., Coroutine] | None = None
    phase: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    condition: Callable[[dict], bool] | None = None
    retry_count: int = 0
    timeout_seconds: float = 30.0
    status: StepStatus = StepStatus.PENDING
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0

    def __post_init__(self) -> None:
        if type(self.retry_count) is not int or self.retry_count < 0:
            raise ValueError("retry_count must be a non-negative integer")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")


@dataclass
class PipelineResult:
    """Result of a pipeline run."""

    pipeline_name: str
    steps: list[PipelineStep]
    final_output: dict[str, Any]
    total_duration_ms: float = 0.0
    success: bool = True

    @property
    def completed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == StepStatus.COMPLETED)

    @property
    def failed_steps(self) -> int:
        return sum(1 for s in self.steps if s.status == StepStatus.FAILED)


class Pipeline:
    """
    A pipeline is a chain of steps for processing tasks.

    Each step can be a kernel, a function, or a condition.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.steps: list[PipelineStep] = []
        self._on_step_complete: list[Callable] = []
        self._on_error: list[Callable] = []

    def add_step(
        self,
        name: str,
        kernel_name: str | None = None,
        func: Callable[..., Coroutine] | None = None,
        phase: str = "",
        config: dict[str, Any] | None = None,
        condition: Callable[[dict], bool] | None = None,
        retry_count: int = 0,
        timeout: float = 30.0,
    ) -> Pipeline:
        """Add a step to the pipeline (fluent API)."""
        self.steps.append(
            PipelineStep(
                name=name,
                kernel_name=kernel_name,
                func=func,
                phase=phase,
                config=config or {},
                condition=condition,
                retry_count=retry_count,
                timeout_seconds=timeout,
            )
        )
        return self

    def on_step_complete(self, callback: Callable[[PipelineStep], Any]) -> Pipeline:
        self._on_step_complete.append(callback)
        return self

    def on_error(self, callback: Callable[[PipelineStep, str | None], Any]) -> Pipeline:
        self._on_error.append(callback)
        return self

    async def _notify(self, callbacks: list[Callable], *args: Any) -> None:
        """Notify sync or async observers without losing the pipeline result."""
        for callback in callbacks:
            try:
                value = callback(*args)
                if inspect.isawaitable(value):
                    await value
            except Exception as exc:
                logger.warning(f"[Pipeline:{self.name}] Observer failed: {exc}")

    async def execute(
        self,
        task: Task,
        noema: Any = None,
        initial_context: dict[str, Any] | None = None,
    ) -> PipelineResult:
        """Execute the pipeline."""
        # Each run owns its context and runtime step state. The pipeline itself
        # only holds reusable step definitions and hooks.
        context = dict(initial_context or {})
        context["task"] = task

        result = PipelineResult(
            pipeline_name=self.name,
            steps=[],
            final_output={},
        )
        t0 = time.monotonic()

        for definition in self.steps:
            step = replace(
                definition,
                status=StepStatus.PENDING,
                result={},
                error=None,
                duration_ms=0.0,
            )
            result.steps.append(step)

            # An invalid prerequisite must stop the pipeline, as before, but
            # keep a typed failure result rather than losing completed state.
            try:
                if step.condition and not step.condition(context):
                    step.status = StepStatus.SKIPPED
                    logger.info(f"[Pipeline:{self.name}] Step '{step.name}' skipped (condition)")
                    continue
            except Exception as exc:
                step.status = StepStatus.FAILED
                step.error = f"Condition failed: {exc}"
                result.success = False
                await self._notify(self._on_step_complete, step)
                await self._notify(self._on_error, step, step.error)
                logger.error(f"[Pipeline:{self.name}] Step '{step.name}' failed: {step.error}")
                break

            # Execution with retry
            step.status = StepStatus.RUNNING
            step_t0 = time.monotonic()

            for attempt in range(step.retry_count + 1):
                try:
                    if step.kernel_name:
                        kernel = noema.kernels.get(step.kernel_name) if noema is not None else None
                        if kernel:
                            step.result = await asyncio.wait_for(
                                kernel.execute(task, **step.config, phase=step.phase),
                                timeout=step.timeout_seconds,
                            )
                        else:
                            step.error = f"Kernel '{step.kernel_name}' not found"
                            step.result = {"error": step.error}
                            step.status = StepStatus.FAILED
                            break
                    elif step.func:
                        step.result = await asyncio.wait_for(
                            step.func(task, context, **step.config),
                            timeout=step.timeout_seconds,
                        )
                    else:
                        step.result = {"status": "noop"}

                    step.error = None
                    step.status = StepStatus.COMPLETED
                    context[step.name] = step.result
                    break

                except TimeoutError:
                    step.error = f"Timeout after {step.timeout_seconds}s"
                    if attempt < step.retry_count:
                        logger.warning(
                            f"[Pipeline:{self.name}] Step '{step.name}' timeout, retrying..."
                        )
                        continue
                    step.status = StepStatus.FAILED
                except Exception as e:
                    step.error = str(e)
                    if attempt < step.retry_count:
                        logger.warning(
                            f"[Pipeline:{self.name}] Step '{step.name}' error: {e}, retrying..."
                        )
                        continue
                    step.status = StepStatus.FAILED

            step.duration_ms = (time.monotonic() - step_t0) * 1000

            # Hooks
            await self._notify(self._on_step_complete, step)

            if step.status == StepStatus.FAILED:
                result.success = False
                await self._notify(self._on_error, step, step.error)
                logger.error(f"[Pipeline:{self.name}] Step '{step.name}' failed: {step.error}")

        result.total_duration_ms = max(0.1, (time.monotonic() - t0) * 1000)
        result.final_output = context
        return result


# ── Built-in pipelines ───────────────────────────────────────────────────────


def create_fullstack_pipeline() -> Pipeline:
    """Full-cycle pipeline: analysis → architecture → code → optimization → security."""
    return (
        Pipeline("fullstack_generation")
        .add_step("analysis", kernel_name="analysis", phase="full")
        .add_step("architecture", kernel_name="architecture", phase="design")
        .add_step("codegen", kernel_name="codegen")
        .add_step("optimization", kernel_name="optimization")
        .add_step("security", kernel_name="security")
    )


def create_quick_prototype_pipeline() -> Pipeline:
    """Quick prototype pipeline: analysis + code only."""
    return (
        Pipeline("quick_prototype")
        .add_step("analysis", kernel_name="analysis", phase="full", timeout=10.0)
        .add_step("codegen", kernel_name="codegen", timeout=15.0)
    )


def create_security_audit_pipeline() -> Pipeline:
    """Security audit pipeline."""
    return (
        Pipeline("security_audit")
        .add_step("analysis", kernel_name="analysis", phase="full")
        .add_step("security", kernel_name="security")
        .add_step("optimization", kernel_name="optimization")
    )


def create_architecture_review_pipeline() -> Pipeline:
    """Architecture review pipeline."""
    return (
        Pipeline("architecture_review")
        .add_step("analysis", kernel_name="analysis", phase="analyze")
        .add_step("architecture", kernel_name="architecture", phase="design")
        .add_step("security", kernel_name="security")
    )
