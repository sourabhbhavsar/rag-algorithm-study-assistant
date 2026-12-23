"""A small tracer: record what happened inside one request, step by step, as structured data.

Vocabulary (the same one OpenTelemetry, Langfuse, LangSmith and Phoenix use):
  trace  everything that happened for ONE request, e.g. one question asked of the book
  span   one timed step inside a trace, e.g. "retrieve" or "generate". Spans can nest.
  attribute  a named fact attached to a span, e.g. the chunk ids retrieved or the token counts

How it is used:

    tracer = Tracer("data/derived/traces.jsonl")
    with tracer.trace(question="how does mergesort work", question_id="q07"):
        with tracer.span("retrieve", k=5) as span:
            hits = search(...)
            span.set(chunks=[h.id for h in hits])

When the `trace` block ends, one JSON line is appended to the file. Code that is not being traced receives NULL_TRACER,
which has the same interface and does nothing, so instrumented code never has to ask "is tracing on?".

Traces hold the exact prompt and answer, which contain book text, so the trace file lives in data/derived (not in Git).
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

DEFAULT_TRACES = Path("data/derived/traces.jsonl")


@dataclass
class SpanRecord:
    span_id: str
    parent_id: str | None
    name: str
    start_ms: float                 # when it began, in milliseconds after the trace began
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        return {"span_id": self.span_id, "parent_id": self.parent_id, "name": self.name,
                "start_ms": round(self.start_ms, 3), "duration_ms": round(self.duration_ms, 3),
                "attributes": self.attributes, "error": self.error}


class SpanHandle:
    """What the code inside a `with tracer.span(...)` block holds, to attach facts it learns along the way."""

    def __init__(self, record: SpanRecord | None):
        self.record = record

    def set(self, **attributes: Any) -> None:
        if self.record is not None:
            self.record.attributes.update(attributes)


class NullTracer:
    """Same interface as Tracer, records nothing. The default, so untraced code and tests pay nothing."""

    last_trace_id: str | None = None

    @contextmanager
    def trace(self, **tags: Any) -> Iterator[None]:
        yield

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[SpanHandle]:
        yield SpanHandle(None)


NULL_TRACER = NullTracer()


class Tracer:
    def __init__(self, path: str | Path = DEFAULT_TRACES, clock: Callable[[], float] = time.perf_counter,
                 wall_clock: Callable[[], float] = time.time, new_id: Callable[[], str] | None = None):
        self.path = Path(path)
        self.clock, self.wall_clock = clock, wall_clock
        self.new_id = new_id or (lambda: uuid.uuid4().hex[:16])
        self._tags: dict[str, Any] | None = None       # set while a trace is open
        self._spans: list[SpanRecord] = []
        self._stack: list[SpanRecord] = []             # the spans currently open, outermost first
        self._t0 = 0.0
        self._trace_id = ""
        self._started = 0.0
        self.last_trace_id: str | None = None          # id of the most recent trace, so callers can print it

    @contextmanager
    def trace(self, **tags: Any) -> Iterator[None]:
        """Open a trace; when the block ends (even by an error) append it to the file as one JSON line."""
        if self._tags is not None:
            raise RuntimeError("a trace is already open: traces do not nest, spans do")
        self._tags, self._spans, self._stack = dict(tags), [], []
        self._trace_id, self._t0, self._started = self.new_id(), self.clock(), self.wall_clock()
        self.last_trace_id = self._trace_id
        try:
            yield
        finally:
            record = {"trace_id": self._trace_id, "started": round(self._started, 3),
                      "duration_ms": round((self.clock() - self._t0) * 1000, 3), "tags": self._tags,
                      "spans": [s.to_dict() for s in self._spans]}
            self._tags = None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[SpanHandle]:
        """Time one step. An error inside is recorded on the span and then raised again, so nothing is hidden."""
        if self._tags is None:
            raise RuntimeError(f"span {name!r} started outside a trace: wrap the request in `with tracer.trace(...)`")
        begin = self.clock()
        record = SpanRecord(self.new_id(), self._stack[-1].span_id if self._stack else None, name,
                            (begin - self._t0) * 1000, attributes=dict(attributes))
        self._spans.append(record)
        self._stack.append(record)
        try:
            yield SpanHandle(record)
        except BaseException as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.duration_ms = (self.clock() - begin) * 1000
            self._stack.pop()


def read_traces(path: str | Path = DEFAULT_TRACES) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
