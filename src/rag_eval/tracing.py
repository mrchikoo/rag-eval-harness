"""OpenTelemetry tracing → Arize Phoenix.

With tracing on, every query emits rag.query → rag.retrieve / rag.generate / rag.judge spans
(OpenInference attribute names), exported over OTLP to Phoenix (default localhost:6006).
With tracing off, a no-op tracer is used, so the eval loop doesn't branch on it.
"""

from __future__ import annotations

import atexit
import os

from opentelemetry import trace

_configured = False


def get_tracer(enabled: bool = False, project: str = "rag-eval-harness"):
    global _configured
    if enabled and not _configured:
        # Plain OTel SDK rather than phoenix.otel.register(): register() crashes with
        # opentelemetry-exporter-otlp-proto-http >= 1.4x (reads a removed `_headers` attribute).
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces")
        provider = TracerProvider(resource=Resource.create({"openinference.project.name": project}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        atexit.register(provider.shutdown)  # flush pending spans before the CLI exits
        _configured = True
    if not enabled:
        return trace.NoOpTracer()
    return trace.get_tracer("rag_eval")
