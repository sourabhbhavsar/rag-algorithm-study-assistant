import json

import pytest

from rag.tracing import NULL_TRACER, Tracer, read_traces


class FakeClock:
    """Time that moves only when the test says so, so durations are exact."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make(tmp_path):
    clock = FakeClock()
    ids = iter(f"id{n}" for n in range(100))
    tracer = Tracer(tmp_path / "t.jsonl", clock=clock, wall_clock=lambda: 1000.0, new_id=lambda: next(ids))
    return tracer, clock


def test_a_trace_is_written_as_one_json_line(tmp_path):
    tracer, clock = make(tmp_path)
    with tracer.trace(question="q?", question_id="q01"):
        with tracer.span("retrieve", k=5) as span:
            clock.advance(0.25)
            span.set(chunk_ids=["a", "b"])
    lines = (tmp_path / "t.jsonl").read_text().splitlines()
    assert len(lines) == 1
    trace = json.loads(lines[0])
    assert trace["tags"] == {"question": "q?", "question_id": "q01"}
    span = trace["spans"][0]
    assert span["name"] == "retrieve" and span["duration_ms"] == 250.0
    assert span["attributes"] == {"k": 5, "chunk_ids": ["a", "b"]}
    assert trace["duration_ms"] == 250.0 and tracer.last_trace_id == trace["trace_id"]


def test_spans_know_their_parent_and_when_they_started(tmp_path):
    tracer, clock = make(tmp_path)
    with tracer.trace():
        with tracer.span("outer"):
            clock.advance(0.1)
            with tracer.span("inner"):
                clock.advance(0.2)
        with tracer.span("after"):
            clock.advance(0.05)
    spans = {s["name"]: s for s in read_traces(tmp_path / "t.jsonl")[0]["spans"]}
    assert spans["outer"]["parent_id"] is None and spans["after"]["parent_id"] is None
    assert spans["inner"]["parent_id"] == spans["outer"]["span_id"]
    assert spans["inner"]["start_ms"] == 100.0
    assert round(spans["outer"]["duration_ms"], 3) == 300.0


def test_an_error_is_recorded_and_then_raised_again(tmp_path):
    tracer, _ = make(tmp_path)
    with pytest.raises(ValueError):
        with tracer.trace():
            with tracer.span("generate"):
                raise ValueError("model is down")
    trace = read_traces(tmp_path / "t.jsonl")[0]          # the trace was still written
    assert trace["spans"][0]["error"] == "ValueError: model is down"


def test_a_span_outside_a_trace_is_an_error_not_a_silent_loss(tmp_path):
    tracer, _ = make(tmp_path)
    with pytest.raises(RuntimeError, match="outside a trace"):
        with tracer.span("retrieve"):
            pass


def test_traces_do_not_nest(tmp_path):
    tracer, _ = make(tmp_path)
    with pytest.raises(RuntimeError, match="already open"):
        with tracer.trace():
            with tracer.trace():
                pass


def test_each_request_is_appended_and_the_next_one_starts_clean(tmp_path):
    tracer, _ = make(tmp_path)
    for name in ("first", "second"):
        with tracer.trace(question=name):
            with tracer.span("step"):
                pass
    traces = read_traces(tmp_path / "t.jsonl")
    assert [t["tags"]["question"] for t in traces] == ["first", "second"]
    assert all(len(t["spans"]) == 1 for t in traces)


def test_null_tracer_has_the_same_interface_and_records_nothing(tmp_path):
    with NULL_TRACER.trace(question="q"):
        with NULL_TRACER.span("retrieve") as span:
            span.set(anything=1)
    assert NULL_TRACER.last_trace_id is None
    assert read_traces(tmp_path / "missing.jsonl") == []


def test_values_that_are_not_json_are_stored_as_text(tmp_path):
    tracer, _ = make(tmp_path)
    with tracer.trace():
        with tracer.span("s") as span:
            span.set(path=tmp_path)                       # a Path is not JSON, and must not crash the request
    assert isinstance(read_traces(tmp_path / "t.jsonl")[0]["spans"][0]["attributes"]["path"], str)
