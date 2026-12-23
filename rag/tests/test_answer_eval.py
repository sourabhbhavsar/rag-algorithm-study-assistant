import numpy as np

from rag.answer_eval import AnswerScore, run, score_answer, summarize
from rag.chunk import Chunk
from rag.evalset import Question
from rag.generate import Answer
from rag.retrieval import Retriever
from rag.setups import Setup
from rag.vectors import EmbedConfig, Hit, VectorIndex


def chunk(cid, section, kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id=section,
                 section_title="T", kind=kind, advanced=False, printed_start=1, printed_end=1, text=cid, words=1,
                 touches=[section])


def hits(*sections):
    return [Hit(rank=i, score=0.9, chunk=chunk(f"{s}-001", s)) for i, s in enumerate(sections, 1)]


Q = Question("a", "steps", "?", ("6.3",), evidence="x")
NC = Question("n", "not_covered", "?", (), absent=("y",))


def test_cited_gold_needs_the_right_section_to_be_cited_not_just_retrieved():
    answer = Answer("?", "Use scheduling [1].", hits("4.2", "6.3"))
    score = score_answer(Q, answer)
    assert score.retrieved_gold and not score.cited_gold and score.cited == 1


def test_citing_the_gold_passage_counts():
    score = score_answer(Q, Answer("?", "Topological order [2].", hits("4.2", "6.3")))
    assert score.cited_gold


def test_invalid_citation_is_counted():
    score = score_answer(Q, Answer("?", "Something [7].", hits("6.3")))
    assert score.invalid == 1 and not score.cited_gold


def test_abstention_on_a_not_covered_question():
    score = score_answer(NC, Answer("?", "NOT COVERED", hits("4.2")))
    assert score.abstained and not score.covered


def test_summary_separates_retrieval_failures_from_answer_failures():
    scores = [
        AnswerScore("1", "t", True, False, 1, 0, True, True),      # found and cited
        AnswerScore("2", "t", True, True, 0, 0, True, False),      # found, but abstained
        AnswerScore("3", "t", True, False, 1, 0, False, False),    # missed, answered anyway: grounded but wrong
        AnswerScore("4", "t", True, True, 0, 0, False, False),     # missed, abstained
        AnswerScore("5", "not_covered", False, True, 0, 0, False, False),
        AnswerScore("6", "not_covered", False, False, 0, 0, False, False),   # answered, cites nothing
    ]
    s = summarize(scores)
    assert s["gold_retrieved"] == {"n": 2, "abstained": 1, "cited_gold": 1, "cited_gold_rate": 0.5}
    assert s["gold_missed"] == {"n": 2, "confident_answers": 1, "abstained": 1}
    assert s["not_covered"]["abstained"] == 1 and s["not_covered"]["n"] == 2
    assert s["citations"]["answers_without_citation"] == 1 and s["citations"]["answers"] == 3


def test_run_uses_the_chat_function_and_reports_each_answer():
    chunks = [chunk("x", "6.3"), chunk("y", "4.2")]
    index = VectorIndex(chunks, np.array([[1, 0], [0, 1]], dtype=np.float32), EmbedConfig("t", "m"))
    retriever = Retriever(Setup(name="t", k=2), index, lambda texts: [[1.0, 0.0] for _ in texts])
    seen = []
    scores = run([Q], retriever, lambda messages: "Order them [1].",
                 on_answer=lambda n, total, q, a, s: seen.append((n, total, q.id)))
    assert scores[0].cited_gold and seen == [(1, 1, "a")]
