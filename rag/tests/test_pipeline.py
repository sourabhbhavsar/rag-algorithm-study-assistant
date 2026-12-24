import numpy as np

from rag.chunk import Chunk
from rag.pipeline import answer_question, answer_without_book
from rag.retrieval import Retriever
from rag.setups import Setup
from rag.tracing import Tracer, read_traces
from rag.vectors import EmbedConfig, VectorIndex


def chunk(cid, section, kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id=section,
                 section_title="T", kind=kind, advanced=False, printed_start=1, printed_end=1, text=f"text {cid}",
                 words=2, touches=[section])


def make_retriever(k=2, **fields):
    chunks = [chunk("a-001", "1.1"), chunk("b-001", "2.1"), chunk("x-001", "2.x", kind="exercises")]
    index = VectorIndex(chunks, np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32), EmbedConfig("plain", "m"))
    return Retriever(Setup(name="test-setup", k=k, **fields), index, lambda texts: [[1.0, 0.0]])


class FakeChat:
    def __init__(self, reply):
        self.reply, self.last_stats = reply, {}

    def __call__(self, messages):
        self.last_stats = {"model": "fake", "prompt_tokens": 12, "output_tokens": 3, "total_ms": 7.0}
        return self.reply


def spans_of(trace):
    return {s["name"]: s for s in trace["spans"]}


def test_a_grounded_request_leaves_the_steps_in_order_and_nests_the_embedding(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer = answer_question("find a", make_retriever(), FakeChat("It is here [1]."), tracer,
                             tags={"question_id": "q01"})
    trace = read_traces(tmp_path / "t.jsonl")[0]
    assert [s["name"] for s in trace["spans"]] == ["retrieve", "embed_query", "build_prompt", "generate", "verify"]
    spans = spans_of(trace)
    assert spans["embed_query"]["parent_id"] == spans["retrieve"]["span_id"]
    assert trace["tags"]["question_id"] == "q01" and trace["tags"]["mode"] == "grounded"
    assert spans["retrieve"]["attributes"]["chunk_ids"] == ["a-001", "b-001"]      # exercises are excluded by default
    assert len(spans["retrieve"]["attributes"]["content_hashes"][0]) == 12
    assert spans["build_prompt"]["attributes"]["messages"][0]["role"] == "system"
    assert spans["generate"]["attributes"]["output"] == "It is here [1]."
    assert spans["generate"]["attributes"]["prompt_tokens"] == 12
    assert spans["verify"]["attributes"]["cited"] == [1] and spans["verify"]["attributes"]["cited_chunks"] == ["a-001"]
    assert answer.cited == [1]


def test_the_trace_records_the_setup_that_produced_it(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer_question("q", make_retriever(k=1, pool=7), FakeChat("ok [1]"), tracer)
    tags = read_traces(tmp_path / "t.jsonl")[0]["tags"]
    assert tags["setup"] == "test-setup"
    assert tags["setup_config"]["pool"] == 7 and tags["setup_config"]["k"] == 1       # replayable from the trace alone


def test_the_setups_k_decides_how_many_passages_the_model_gets(tmp_path):
    answer = answer_question("q", make_retriever(k=1), FakeChat("ok [1]"))
    assert len(answer.hits) == 1


def test_verify_step_records_abstention_and_invented_citations(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer_question("q", make_retriever(), FakeChat("NOT COVERED"), tracer)
    answer_question("q", make_retriever(), FakeChat("Made up [9]."), tracer)
    first, second = (spans_of(t)["verify"]["attributes"] for t in read_traces(tmp_path / "t.jsonl"))
    assert first["abstained"] is True
    assert second["invalid_citations"] == [9]


def test_the_closed_book_path_has_no_retrieval_spans(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer = answer_without_book("q?", FakeChat("from memory"), tracer)
    trace = read_traces(tmp_path / "t.jsonl")[0]
    assert [s["name"] for s in trace["spans"]] == ["build_prompt", "generate"]
    assert trace["tags"]["mode"] == "closed-book" and answer.mode == "closed-book"


def test_untraced_use_needs_no_tracer():
    answer = answer_question("q", make_retriever(k=1), lambda messages: "ok [1]")      # a plain function, no last_stats
    assert answer.text == "ok [1]"


class SchemaChat:
    """A chat that accepts the `schema` argument, like OllamaChat, and returns a fixed JSON reply."""

    def __init__(self, reply):
        self.reply, self.last_stats, self.schema_seen = reply, {}, None

    def __call__(self, messages, schema=None):
        self.schema_seen = schema
        return self.reply


GOOD = ('{"claims": [{"claim": "It is here.", "passage": 1, "quote": "the quick brown fox jumps over the lazy dog"}],'
        ' "not_covered": false}')
FABRICATED = ('{"claims": [{"claim": "It is here.", "passage": 1, "quote": "a sentence that is nowhere in the passage at all"}],'
              ' "not_covered": false}')


def make_evidence_retriever():
    retriever = make_retriever()
    retriever.index.chunks[0].text = "Once upon a time the quick brown fox jumps over the lazy dog and runs away."
    return Retriever(Setup(name="ev", k=2, answer_format="evidence"), retriever.index, retriever.embed)


def test_the_evidence_format_sends_the_schema_and_records_a_verified_answer(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    chat = SchemaChat(GOOD)
    answer = answer_question("q", make_evidence_retriever(), chat, tracer)
    assert chat.schema_seen is not None and answer.format == "evidence" and answer.text == "It is here. [1]"
    verify = spans_of(read_traces(tmp_path / "t.jsonl")[0])["verify"]["attributes"]
    assert verify["fully_verified"] is True and verify["fabricated_quotes"] == 0
    assert verify["claim_status"] == ["verified"] and "all 1 claims" in verify["verification_reason"]


def test_a_fabricated_quote_is_visible_in_the_trace(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer_question("q", make_evidence_retriever(), SchemaChat(FABRICATED), tracer)
    verify = spans_of(read_traces(tmp_path / "t.jsonl")[0])["verify"]["attributes"]
    assert verify["fully_verified"] is False and verify["fabricated_quotes"] == 1
    assert verify["verification_reason"] == "1 of 1 claims not verified: claim 1 (quote not found)"


def test_an_unreadable_reply_is_recorded_not_crashed_on(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer = answer_question("q", make_evidence_retriever(), SchemaChat("garbage"), tracer)
    verify = spans_of(read_traces(tmp_path / "t.jsonl")[0])["verify"]["attributes"]
    assert answer.format_error and verify["format_error"] and "fully_verified" not in verify


def test_the_prose_format_never_sends_a_schema():
    seen = []
    answer_question("q", make_retriever(k=1), lambda messages: seen.append(messages) or "ok [1]")   # a chat with no schema parameter
    assert len(seen) == 1
