import math

from rag.traces import answer_of, find, one_line, percentile, render_tree, span_stats, stats_report, token_totals


def make_trace(trace_id, total_ms, generate_ms, output="It is here [1].", abstained=False, qid="q01", error=None):
    return {"trace_id": trace_id, "started": 1000.0, "duration_ms": total_ms,
            "tags": {"question": "How does it work?", "mode": "grounded", "question_id": qid},
            "spans": [
                {"span_id": "s1", "parent_id": None, "name": "retrieve", "start_ms": 0, "duration_ms": 5.0,
                 "attributes": {"chunk_ids": ["a-001"], "scores": [0.8]}, "error": None},
                {"span_id": "s2", "parent_id": None, "name": "generate", "start_ms": 5, "duration_ms": generate_ms,
                 "attributes": {"output": output, "prompt_tokens": 100, "output_tokens": 20,
                                "messages": [{"role": "user", "content": "Q"}]}, "error": error},
                {"span_id": "s3", "parent_id": "s2", "name": "verify", "start_ms": 6, "duration_ms": 0.1,
                 "attributes": {"cited": [] if abstained else [1], "abstained": abstained, "invalid_citations": []},
                 "error": None}]}


def test_percentile_is_nearest_rank():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 100
    assert percentile([7], 95) == 7
    assert math.isnan(percentile([], 50))


def test_span_stats_and_token_totals_are_summed_per_step():
    traces = [make_trace("a", 100, 80), make_trace("b", 300, 280)]
    stats = span_stats(traces)
    assert stats["generate"]["n"] == 2 and stats["generate"]["max"] == 280 and stats["retrieve"]["p50"] == 5.0
    assert token_totals(traces) == {"prompt_tokens": 200, "output_tokens": 40}
    assert "generate" in stats_report(traces) and "200 in the prompts" in stats_report(traces)


def test_find_accepts_a_shortened_id_and_rejects_an_ambiguous_one():
    traces = [make_trace("abc123", 1, 1), make_trace("abd999", 1, 1)]
    assert find(traces, "abc")["trace_id"] == "abc123"
    assert find(traces, "ab") is None
    assert find(traces, "zzz") is None


def test_one_line_flags_abstention_and_errors():
    assert "ABSTAIN" in one_line(make_trace("a", 1000, 900, abstained=True))
    assert "cites [1]" in one_line(make_trace("a", 1000, 900))
    assert "ERROR" in one_line(make_trace("a", 1000, 900, error="ValueError: x"))


def test_tree_shows_nesting_and_only_shows_the_prompt_when_asked():
    trace = make_trace("a", 100, 80)
    short = render_tree(trace)
    assert "  verify" in short and "chunk_ids" in short and "--- user ---" not in short
    assert "--- user ---" in render_tree(trace, full=True)


def test_answer_of_reads_the_generate_step():
    assert answer_of(make_trace("a", 1, 1, output="hello")) == "hello"
