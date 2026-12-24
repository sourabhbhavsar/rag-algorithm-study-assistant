import json

import pytest

from rag.chunk import Chunk
from rag.corrective import (GRADE_SCHEMA, REWRITE_SCHEMA, CorrectiveRetriever, parse_grade, parse_queries,
                            rewrite_messages)
from rag.generate import ModelTimeout
from rag.pipeline import answer_question
from rag.setups import Setup
from rag.tracing import Tracer, read_traces
from rag.vectors import Hit


def hit(cid, rank=1):
    chunk = Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id=cid, section_title="T",
                  kind="section", advanced=False, printed_start=1, printed_end=1, text=f"text of {cid}", words=3,
                  touches=[cid])
    return Hit(rank=rank, score=1.0, chunk=chunk)


class FakeBase:
    """Returns different passages depending on the query text, and remembers what it was asked."""

    def __init__(self, results, max_retries=2, abstain=False):
        self.results, self.asked = results, []
        self.setup, self.index, self.embed = Setup(name="t", k=2, max_retries=max_retries,
                                                   abstain_when_unsure=abstain), None, None

    def retrieve(self, question, k=None, tracer=None):
        self.asked.append(question)
        return [hit(c, r) for r, c in enumerate(self.results.get(question, ["junk"]), start=1)][:k or 2]


class FakeChat:
    """Grades 'sufficient' only when the passages contain `good_chunk`; rewrites to the queries it is given."""

    def __init__(self, good_chunk="gold", rewrites=(("topological sort", "dependency order"),)):
        self.good_chunk, self.rewrites, self.calls = good_chunk, list(rewrites), []

    def __call__(self, messages, schema=None):
        self.calls.append("grade" if schema == GRADE_SCHEMA else "rewrite")
        if schema == GRADE_SCHEMA:
            ok = f"text of {self.good_chunk}" in messages[-1]["content"]
            return json.dumps({"reason": "r", "sufficient": ok})
        queries = self.rewrites.pop(0) if self.rewrites else ()
        return json.dumps({"queries": list(queries)})


def test_a_question_whose_first_search_is_good_is_never_rewritten():
    base, chat = FakeBase({"q": ["gold", "x"]}), FakeChat()
    retriever = CorrectiveRetriever(base, chat)
    hits = retriever.retrieve("q")
    assert [h.chunk.chunk_id for h in hits] == ["gold", "x"] and base.asked == ["q"]
    assert chat.calls == ["grade"] and retriever.last_outcome.rounds == 0 and retriever.last_outcome.sufficient is True


def test_a_bad_first_search_triggers_a_rewrite_and_the_new_results_are_merged_in():
    base = FakeBase({"q": ["junk1", "junk2"], "topological sort": ["gold", "other"], "dependency order": ["gold"]})
    chat = FakeChat()
    retriever = CorrectiveRetriever(base, chat)
    hits = retriever.retrieve("q")
    assert base.asked == ["q", "topological sort", "dependency order"]
    assert hits[0].chunk.chunk_id == "gold"                       # found by both rewrites, so it ranks first
    out = retriever.last_outcome
    assert out.rounds == 1 and out.sufficient is True and out.queries == ["topological sort", "dependency order"]
    assert chat.calls == ["grade", "rewrite", "grade"]


def test_retries_are_bounded_and_giving_up_is_recorded():
    base = FakeBase({}, max_retries=2)
    chat = FakeChat(rewrites=[("a one", "a two"), ("b one", "b two"), ("c one", "c two")])
    retriever = CorrectiveRetriever(base, chat)
    retriever.retrieve("q")
    out = retriever.last_outcome
    assert out.rounds == 2 and out.gave_up and chat.calls.count("rewrite") == 2          # never a third rewrite
    assert len(base.asked) == 1 + 2 * 2


def test_with_no_retries_allowed_the_grade_is_recorded_but_nothing_is_rewritten():
    base, chat = FakeBase({}, max_retries=0), FakeChat()
    retriever = CorrectiveRetriever(base, chat)
    retriever.retrieve("q")
    assert retriever.last_outcome.rounds == 0 and retriever.last_outcome.gave_up and chat.calls == ["grade"]


def test_the_rewrite_is_told_which_earlier_queries_failed():
    messages = rewrite_messages("q", ["q", "first try", "second try"])
    assert "first try" in messages[-1]["content"] and "second try" in messages[-1]["content"]
    assert "Earlier queries" not in rewrite_messages("q", ["q"])[-1]["content"]


def toc_chunk(chapter, section_id, title, kind="section", chapter_title="Depth-First Search"):
    return Chunk(chunk_id=f"{section_id}-001", strategy="structure", chapter=chapter, chapter_title=chapter_title,
                 section_id=section_id, section_title=title, kind=kind, advanced=False, printed_start=1, printed_end=1,
                 text="x", words=1, touches=[section_id])


def test_the_table_of_contents_lists_chapters_and_sections_once_and_skips_exercises():
    from rag.corrective import table_of_contents
    chunks = [toc_chunk(6, "6", "Depth-First Search", "intro"), toc_chunk(6, "6.3", "Topological Sort"),
              toc_chunk(6, "6.3", "Topological Sort"), toc_chunk(6, "6.x", "Exercises", "exercises")]
    assert table_of_contents(chunks) == "Chapter 6: Depth-First Search\n  6.3 Topological Sort"


def test_the_rewriter_sees_the_contents_only_when_given_them():
    plain = rewrite_messages("q", ["q"])[0]["content"]
    grounded = rewrite_messages("q", ["q"], "Chapter 6: Depth-First Search\n  6.3 Topological Sort")[0]["content"]
    assert "Topological Sort" not in plain and "Topological Sort" in grounded and "never invent" in grounded


def test_the_corrective_retriever_passes_its_contents_to_the_rewriter():
    seen = []

    class Spy(FakeChat):
        def __call__(self, messages, schema=None):
            if schema == REWRITE_SCHEMA:
                seen.append(messages[0]["content"])
            return super().__call__(messages, schema)

    CorrectiveRetriever(FakeBase({}, max_retries=1), Spy(), contents="  6.3 Topological Sort").retrieve("q")
    assert "6.3 Topological Sort" in seen[0]


def test_repeated_or_empty_queries_are_dropped_and_at_most_two_kept():
    reply = json.dumps({"queries": ["Topological Sort", "  ", "new idea", "another", 7]})
    assert parse_queries(reply, ["q", "topological sort"]) == ["new idea", "another"]
    assert parse_queries("not json", ["q"]) == [] and parse_queries('{"nope": 1}', ["q"]) == []


def test_an_unreadable_grade_is_not_a_no():
    for reply in ("garbage", '{"reason": "x"}', '{"sufficient": "yes"}'):
        assert parse_grade(reply).sufficient is None
    assert parse_grade('{"reason": "r", "sufficient": false}').sufficient is False


def test_a_grader_timeout_fails_open_and_keeps_the_passages():
    class Slow:
        def __call__(self, messages, schema=None):
            raise ModelTimeout("slow")

    retriever = CorrectiveRetriever(FakeBase({"q": ["a", "b"]}), Slow())
    hits = retriever.retrieve("q")
    assert [h.chunk.chunk_id for h in hits] == ["a", "b"]
    assert retriever.last_outcome.sufficient is None and not retriever.last_outcome.gave_up


def test_a_rewrite_timeout_also_fails_open():
    class GradeThenStall:
        def __call__(self, messages, schema=None):
            if schema == GRADE_SCHEMA:
                return json.dumps({"reason": "r", "sufficient": False})
            raise ModelTimeout("slow")

    retriever = CorrectiveRetriever(FakeBase({}), GradeThenStall())
    retriever.retrieve("q")
    assert retriever.last_outcome.sufficient is None and not retriever.last_outcome.gave_up


def test_the_loop_leaves_grade_and_rewrite_steps_in_the_trace(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    retriever = CorrectiveRetriever(FakeBase({"topological sort": ["gold"], "dependency order": ["gold"]}), FakeChat())
    with tracer.trace(source="test"):
        retriever.retrieve("q", tracer=tracer)
    names = [s["name"] for s in read_traces(tmp_path / "t.jsonl")[0]["spans"]]
    assert names.count("grade") == 2 and names.count("rewrite") == 1 and "corrective" in names


# ---- the pipeline: giving up means no answer is written ---------------------------------------------

def test_by_default_a_grader_that_gives_up_does_not_stop_the_answer_model():
    """The grader only triggers retries; the answer model still sees the passages and may abstain by itself."""
    retriever = CorrectiveRetriever(FakeBase({}, max_retries=1), FakeChat(rewrites=[("x one", "x two")]))
    answer = answer_question("q", retriever, lambda messages, schema=None: "A guess [1].")
    assert answer.gave_up and answer.retrieval_rounds == 1 and not answer.abstained and answer.text == "A guess [1]."


def test_when_asked_to_abstain_a_given_up_retrieval_skips_the_answer_model(tmp_path):
    retriever = CorrectiveRetriever(FakeBase({}, max_retries=1, abstain=True), FakeChat(rewrites=[("x one", "x two")]))
    answered = []
    tracer = Tracer(tmp_path / "t.jsonl")
    answer = answer_question("q", retriever, lambda messages, schema=None: answered.append(1) or "an answer", tracer)
    assert answer.abstained and answer.gave_up and answer.retrieval_rounds == 1 and answered == []
    generate = [s for s in read_traces(tmp_path / "t.jsonl")[0]["spans"] if s["name"] == "generate"][0]
    assert "insufficient" in generate["attributes"]["skipped"]


def test_when_the_grader_is_satisfied_the_answer_model_runs_and_the_rounds_are_recorded():
    retriever = CorrectiveRetriever(FakeBase({"q": ["junk"], "topological sort": ["gold"], "dependency order": ["gold"]}),
                                    FakeChat())
    answer = answer_question("q", retriever, lambda messages, schema=None: "Order them [1].")
    assert not answer.abstained and not answer.gave_up and answer.retrieval_rounds == 1


def test_a_plain_retriever_never_abstains_by_itself():
    from rag.retrieval import Retriever
    import numpy as np
    from rag.vectors import EmbedConfig, VectorIndex
    chunk = hit("a").chunk
    retriever = Retriever(Setup(name="t", k=1), VectorIndex([chunk], np.array([[1, 0]], dtype=np.float32),
                                                            EmbedConfig("plain", "m")), lambda texts: [[1.0, 0.0]])
    answer = answer_question("q", retriever, lambda messages: "ok [1]")
    assert not answer.gave_up and answer.retrieval_rounds == 0


def test_the_setup_rejects_an_absurd_retry_count():
    with pytest.raises(ValueError, match="max_retries"):
        Setup(name="t", max_retries=9)
    assert Setup(name="t").max_retries == 0
