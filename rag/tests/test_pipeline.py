import numpy as np

from rag.chunk import Chunk
from rag.pipeline import answer_question, answer_without_book
from rag.tracing import Tracer, read_traces
from rag.vectors import EmbedConfig, VectorIndex


def chunk(cid, section, kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id=section,
                 section_title="T", kind=kind, advanced=False, printed_start=1, printed_end=1, text=f"text {cid}",
                 words=2, touches=[section])


def make_index():
    chunks = [chunk("a-001", "1.1"), chunk("b-001", "2.1"), chunk("x-001", "2.x", kind="exercises")]
    matrix = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32)
    return VectorIndex(chunks, matrix, EmbedConfig("plain", "m"))


class FakeChat:
    def __init__(self, reply):
        self.reply, self.last_stats = reply, {}

    def __call__(self, messages):
        self.last_stats = {"model": "fake", "prompt_tokens": 12, "output_tokens": 3, "total_ms": 7.0}
        return self.reply


def test_a_grounded_request_leaves_the_five_steps_in_order(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer = answer_question("find a", make_index(), lambda texts: [[1.0, 0.0]], FakeChat("It is here [1]."), tracer,
                             k=2, kinds={"section", "intro"}, tags={"question_id": "q01"})
    trace = read_traces(tmp_path / "t.jsonl")[0]
    assert [s["name"] for s in trace["spans"]] == ["embed_query", "retrieve", "build_prompt", "generate", "verify"]
    assert trace["tags"]["question_id"] == "q01" and trace["tags"]["mode"] == "grounded"
    spans = {s["name"]: s["attributes"] for s in trace["spans"]}
    assert spans["retrieve"]["chunk_ids"] == ["a-001", "b-001"]        # the exercises chunk was filtered out
    assert len(spans["retrieve"]["content_hashes"][0]) == 12
    assert spans["build_prompt"]["messages"][0]["role"] == "system"
    assert spans["generate"]["output"] == "It is here [1]." and spans["generate"]["prompt_tokens"] == 12
    assert spans["verify"]["cited"] == [1] and spans["verify"]["cited_chunks"] == ["a-001"]
    assert answer.cited == [1]


def test_verify_step_records_abstention_and_invented_citations(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    embed = lambda texts: [[1.0, 0.0]]
    answer_question("q", make_index(), embed, FakeChat("NOT COVERED"), tracer, k=2)
    answer_question("q", make_index(), embed, FakeChat("Made up [9]."), tracer, k=2)
    first, second = (next(s for s in t["spans"] if s["name"] == "verify")["attributes"]
                     for t in read_traces(tmp_path / "t.jsonl"))
    assert first["abstained"] is True
    assert second["invalid_citations"] == [9]


def test_the_closed_book_path_has_no_retrieval_spans(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    answer = answer_without_book("q?", FakeChat("from memory"), tracer)
    trace = read_traces(tmp_path / "t.jsonl")[0]
    assert [s["name"] for s in trace["spans"]] == ["build_prompt", "generate"]
    assert trace["tags"]["mode"] == "closed-book" and answer.mode == "closed-book"


def test_untraced_use_needs_no_tracer():
    answer = answer_question("q", make_index(), lambda texts: [[0.0, 1.0]], lambda messages: "ok [1]", k=1)
    assert answer.text == "ok [1]"                                    # a plain function without last_stats works too
