"""OpenTelemetry spans from audit events. Questions and answers are never put on spans.

    Pipeline(on_event=OtelExporter())

Configure the SDK and exporter in your application as usual.
"""

from .errors import ConfigError


class OtelExporter:
    def __init__(self, tracer=None):
        if tracer is None:
            try:
                from opentelemetry import trace
            except ImportError as error:
                raise ConfigError("install the extra: pip install '.[otel]'") from error
            tracer = trace.get_tracer("ragkit")
        self.tracer = tracer

    def __call__(self, event: dict) -> None:
        lineage = event.get("lineage", {})
        end = self._nanos(event)
        attributes = {
            "rag.tenant_id": event["tenant"],
            "rag.audit_id": event.get("audit_id", ""),
            "rag.retrieval.latency_ms"
            if event["event"] == "context"
            else "rag.latency_ms": event.get("latency_ms", 0),
            "rag.chunks.count": len(lineage.get("sources", [])),
            "rag.llm.tokens": lineage.get("tokens", 0),
            "rag.abstained": bool(event.get("abstained")),
            "rag.cache_hit": bool(event.get("cache_hit")),
        }
        start = end - event.get("latency_ms", 0) * 1_000_000
        span = self.tracer.start_span(
            f"rag.{event['event']}", start_time=start, attributes=attributes
        )
        span.end(end_time=end)

    @staticmethod
    def _nanos(event: dict) -> int:
        from datetime import datetime

        return int(datetime.fromisoformat(event["time"]).timestamp() * 1_000_000_000)
