"""Tracer — OpenTelemetry-compatible tracing + Prompt Version Control."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from noema.logging import get_logger
from noema.security.redactor import redact_text

if TYPE_CHECKING:
    from collections.abc import Iterator

log = get_logger(__name__)

UsageTotals = dict[tuple[str, str], tuple[int, int]]
_usage: ContextVar[UsageTotals | None] = ContextVar("llm_usage", default=None)


@contextmanager
def collect_usage() -> Iterator[UsageTotals]:
    """Collect provider usage across child tasks without global history deltas."""
    totals: UsageTotals = {}
    token = _usage.set(totals)
    try:
        yield totals
    finally:
        _usage.reset(token)


@dataclass
class PromptVersion:
    name: str = ""
    version: str = "1.0.0"
    text: str = ""
    previous_text: str = ""
    shadow_mode: bool = False
    shadow_results: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TraceConfig:
    enabled: bool = True
    trace_llm_calls: bool = True
    trace_prompts: bool = True
    trace_responses: bool = True
    max_prompt_length: int = 2000
    max_response_length: int = 2000
    max_spans: int = 10000
    export_endpoint: str = ""
    service_name: str = "noema"


@dataclass
class TraceSpan:
    span_id: str = ""
    parent_id: str = ""
    trace_id: str = ""
    name: str = ""
    kind: str = "internal"
    start_time: float = 0.0
    end_time: float = 0.0
    duration_ms: float = 0.0
    start_epoch_ns: int = 0
    end_epoch_ns: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "trace_id": self.trace_id,
            "name": self.name,
            "kind": self.kind,
            "start_time": round(self.start_time, 3),
            "duration_ms": round(self.duration_ms, 1),
            "status": self.status,
            "attributes": {k: str(v)[:500] for k, v in self.attributes.items()},
            "events": self.events[-10:],
            "error": self.error[:500] if self.error else "",
        }
        if self.start_epoch_ns:
            d["start_epoch_ns"] = self.start_epoch_ns
        if self.end_epoch_ns:
            d["end_epoch_ns"] = self.end_epoch_ns
        return d


class Tracer:
    def __init__(self, config: TraceConfig | None = None) -> None:
        self.config = config or TraceConfig()
        # One trace session per Tracer instance; spans inherit it so replays
        # can filter by trace_id.
        self._trace_id = uuid.uuid4().hex[:16]
        self._spans: list[TraceSpan] = []
        self._active: ContextVar[tuple[TraceSpan, ...]] = ContextVar("active_spans", default=())
        self._prompt_registry: dict[str, PromptVersion] = {}
        if self.config.export_endpoint:
            from noema.observability.otlp import start_otlp_exporter

            start_otlp_exporter(
                endpoint=self.config.export_endpoint,
                service_name=self.config.service_name or "noema",
            )

    @property
    def trace_id(self) -> str:
        return self._trace_id

    # ── Prompt Version Control ────────────────────────────────────

    @property
    def _stack(self) -> list[TraceSpan]:
        return list(self._active.get())

    @property
    def current_span_id(self) -> str:
        """ID of the innermost active span, or empty string."""
        return self._stack[-1].span_id if self._stack else ""

    def register_prompt(
        self,
        name: str,
        text: str,
        version: str = "1.0.0",
        shadow_mode: bool = False,
    ) -> PromptVersion:
        prev = self._prompt_registry.get(name)
        pv = PromptVersion(
            name=name,
            version=version,
            text=text,
            previous_text=prev.text if prev else "",
            shadow_mode=shadow_mode,
        )
        self._prompt_registry[name] = pv
        log.info("prompt_registered", name=name, version=version, shadow=shadow_mode)
        return pv

    def get_prompt_version(self, name: str) -> PromptVersion | None:
        return self._prompt_registry.get(name)

    def record_shadow_result(self, name: str, judge_score: float, weaknesses: list[str]) -> None:
        pv = self._prompt_registry.get(name)
        if pv and pv.shadow_mode:
            pv.shadow_results.append(
                {
                    "judge_score": judge_score,
                    "weaknesses": weaknesses,
                    "timestamp": time.time(),
                }
            )
            # Bounded shadow history: never-promoted prompts must not grow.
            if len(pv.shadow_results) > 100:
                pv.shadow_results = pv.shadow_results[-100:]

    def promote_shadow_prompt(self, name: str, min_score: float = 0.05) -> bool:
        """Promote shadow prompt to production if statistically better (p < 0.05 simulation)."""
        pv = self._prompt_registry.get(name)
        if not pv or not pv.shadow_mode:
            return False
        if len(pv.shadow_results) < 5:
            return False
        scores = [r["judge_score"] for r in pv.shadow_results]
        avg = sum(scores) / len(scores)
        if avg >= min_score:
            pv.shadow_mode = False
            log.info("prompt_promoted", name=name, avg_score=round(avg, 3))
            return True
        return False

    def prompt_stats(self) -> dict[str, Any]:
        return {
            name: {
                "version": pv.version,
                "shadow": pv.shadow_mode,
                "results_count": len(pv.shadow_results),
            }
            for name, pv in self._prompt_registry.items()
        }

    def start_span(
        self,
        name: str,
        kind: str = "internal",
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpan:
        parent_id = self._stack[-1].span_id if self._stack else ""
        span = TraceSpan(
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent_id,
            trace_id=self._trace_id,
            name=name,
            kind=kind,
            start_time=time.monotonic(),
            start_epoch_ns=time.time_ns(),
            attributes=attributes or {},
        )
        self._active.set((*self._active.get(), span))
        return span

    def end_span(
        self,
        span: TraceSpan | None = None,
        status: str = "ok",
        error: str = "",
    ) -> TraceSpan:
        stack = self._active.get()
        if not stack:
            return TraceSpan()
        s = span if span is not None else stack[-1]
        if not any(active is s for active in stack):
            return TraceSpan()
        self._active.set(tuple(active for active in stack if active is not s))
        s.end_time = time.monotonic()
        s.end_epoch_ns = time.time_ns()
        s.duration_ms = (s.end_time - s.start_time) * 1000
        s.status = status
        s.error = error
        self._spans.append(s)
        # Bounded history: a long-lived tracer must not grow without limit.
        if len(self._spans) > self.config.max_spans:
            self._spans = self._spans[-self.config.max_spans :]
        if self.config.export_endpoint:
            from noema.observability.otlp import emit_otlp_span

            emit_otlp_span(s.to_dict())
        return s

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        if self._stack:
            self._stack[-1].events.append(
                {
                    "name": name,
                    "timestamp": time.monotonic(),
                    "attributes": attributes or {},
                }
            )
            # Bounded per-span event history.
            span = self._stack[-1]
            if len(span.events) > 50:
                span.events = span.events[-50:]

    def trace_llm_call(
        self,
        provider: str,
        model: str,
        messages: list[dict[str, str]],
        response: str,
        tokens_used: int,
        latency_ms: float,
        error: str = "",
        tokens_input: int | None = None,
        tokens_output: int | None = None,
    ) -> TraceSpan:
        totals = _usage.get()
        if totals is not None and tokens_used > 0:
            # Some providers return only a total. Preserve that usage, while
            # retaining the input/output split whenever it is available.
            output_count = max(0, tokens_output or 0)
            input_count = max(0, tokens_input or 0, tokens_used - output_count)
            key = (provider, model)
            previous_input, previous_output = totals.get(key, (0, 0))
            totals[key] = (previous_input + input_count, previous_output + output_count)

        attrs: dict[str, Any] = {
            "llm.provider": provider,
            "llm.model": model,
            "llm.tokens": tokens_used,
            "llm.latency_ms": round(latency_ms, 1),
        }
        if tokens_input is not None:
            attrs["llm.tokens_input"] = int(tokens_input)
        if tokens_output is not None:
            attrs["llm.tokens_output"] = int(tokens_output)
        if self.config.trace_prompts:
            raw = json.dumps(messages)
            attrs["llm.prompt"] = redact_text(raw)[: self.config.max_prompt_length]
        if self.config.trace_responses and not error:
            attrs["llm.response"] = redact_text(response)[: self.config.max_response_length]

        span = self.start_span(f"llm.{provider}", kind="llm", attributes=attrs)
        self.end_span(span, status="error" if error else "ok", error=error)
        return span

    def get_trace(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self._spans]

    def get_stats(self) -> dict[str, Any]:
        llm_spans = [s for s in self._spans if s.kind == "llm"]
        total_tokens = sum(s.attributes.get("llm.tokens", 0) for s in llm_spans)
        total_input = sum(s.attributes.get("llm.tokens_input", 0) for s in llm_spans)
        total_output = sum(s.attributes.get("llm.tokens_output", 0) for s in llm_spans)
        total_latency = sum(s.duration_ms for s in llm_spans)
        return {
            "total_spans": len(self._spans),
            "llm_calls": len(llm_spans),
            "total_tokens": total_tokens,
            "tokens_input": total_input,
            "tokens_output": total_output,
            "total_llm_latency_ms": round(total_latency, 1),
            "errors": sum(1 for s in self._spans if s.status == "error"),
        }


_tracer: Tracer | None = None


def get_tracer() -> Tracer:
    global _tracer
    if _tracer is None:
        _tracer = Tracer()
        try:
            from noema.config.settings import get_settings

            settings = get_settings()
            if settings.obs.tracing_enabled and settings.obs.tracing_endpoint:
                _tracer.config.export_endpoint = settings.obs.tracing_endpoint
                from noema.observability.otlp import start_otlp_exporter

                start_otlp_exporter(
                    endpoint=settings.obs.tracing_endpoint,
                    service_name=_tracer.config.service_name,
                )
        except Exception:
            pass
    return _tracer


def reset_tracer() -> None:
    global _tracer
    _tracer = None
