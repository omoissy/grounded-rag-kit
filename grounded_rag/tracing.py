"""Structured JSON logs and lightweight spans (retrieve, rerank, generate, verify).

No collector needed: spans go to the log stream and into API responses. To export to an
OpenTelemetry backend, wrap Tracer.span with an OTel span; the call sites stay the same.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager

log = logging.getLogger("grounded_rag")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(record.created, 3), "level": record.levelname, "msg": record.getMessage()}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log.handlers = [handler]
    log.setLevel(level)
    log.propagate = False


class Tracer:
    def __init__(self, trace_id: str | None = None):
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.spans: list[dict] = []

    @contextmanager
    def span(self, name: str, **attrs):
        start = time.perf_counter()
        try:
            yield attrs
        finally:
            ms = round((time.perf_counter() - start) * 1000, 1)
            span = {"name": name, "ms": ms, **attrs}
            self.spans.append(span)
            log.info("span", extra={"fields": {"trace_id": self.trace_id, **span}})

    def to_dict(self) -> dict:
        return {"trace_id": self.trace_id, "spans": self.spans}
