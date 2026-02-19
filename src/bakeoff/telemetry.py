"""C6 OpenTelemetry GenAI semantic conventions adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


@dataclass
class SanitizedSpanRecord:
    """In-memory sanitized GenAI span representation matching C6 contract."""

    trace_id: str
    span_id: str
    attributes: dict[str, Any]


class InMemorySanitizedExporter(SpanExporter):
    """Collects sanitized C6 spans without prompt or response text."""

    def __init__(self) -> None:
        self.records: list[SanitizedSpanRecord] = []

    def export(self, spans: Any) -> SpanExportResult:
        for span in spans:
            ctx = span.get_span_context()
            attrs = dict(span.attributes or {})
            attrs.pop("gen_ai.prompt", None)
            attrs.pop("gen_ai.completion", None)
            self.records.append(
                SanitizedSpanRecord(
                    trace_id=f"{ctx.trace_id:032x}",
                    span_id=f"{ctx.span_id:016x}",
                    attributes=attrs,
                )
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


_PROVIDER_INITIALIZED = False
_EXPORTER = InMemorySanitizedExporter()


def get_tracer(name: str = "bakeoff.llm") -> trace.Tracer:
    """Return configured OpenTelemetry tracer with sanitized C6 span capture."""
    global _PROVIDER_INITIALIZED
    if not _PROVIDER_INITIALIZED:
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        trace.set_tracer_provider(provider)
        _PROVIDER_INITIALIZED = True
    return trace.get_tracer(name)


def record_llm_span(
    *,
    provider: str,
    operation: str,
    request_model: str,
    response_model: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    cost_inr: float,
    case_id: str,
    run_id: str = "local",
    tenant: str = "public_rbi_sebi",
) -> dict[str, Any]:
    """Emit one OpenTelemetry GenAI span and return its C6 attribute dictionary."""
    tracer = get_tracer()
    attrs: dict[str, Any] = {
        "gen_ai.provider.name": provider,
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": request_model,
        "gen_ai.response.model": response_model,
        "gen_ai.usage.input_tokens": input_tokens,
        "gen_ai.usage.cached_input_tokens": cached_input_tokens,
        "gen_ai.usage.output_tokens": output_tokens,
        "app.cost_usd": round(float(cost_usd), 8),
        "app.cost_inr": round(float(cost_inr), 6),
        "app.tenant": tenant,
        "app.run_id": run_id,
        "app.eval.case_id": case_id,
    }
    with tracer.start_as_current_span(f"gen_ai.{operation}", attributes=attrs) as span:
        ctx = span.get_span_context()
        return {
            "trace_id": f"{ctx.trace_id:032x}",
            "span_id": f"{ctx.span_id:016x}",
            **attrs,
        }


def export_sanitized_trace_fixtures(path: Path, limit: int = 10) -> None:
    """Persist recent sanitized spans as JSON fixtures for contract verification."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"trace_id": r.trace_id, "span_id": r.span_id, **r.attributes}
        for r in _EXPORTER.records[-limit:]
    ]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
