import math

import numpy as np

from rag.bm25 import BM25Index
from rag.chunk import Chunk
from rag.hybrid import HybridIndex, rrf
from rag.vectors import EmbedConfig, Hit, VectorIndex


def chunk(cid, text="x", section="1.1", kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id=section,
                 section_title="T", kind=kind, advanced=False, printed_start=1, printed_end=1, text=text,
                 words=len(text.split()), touches=[section])


def ranking(*ids):
    return [Hit(rank=i, score=1.0, chunk=chunk(cid)) for i, cid in enumerate(ids, start=1)]


def test_passages_found_by_both_lists_beat_passages_found_by_one():
    fused = rrf([ranking("a", "b", "c"), ranking("c", "b", "d")])
    assert {h.chunk.chunk_id for h in fused[:2]} == {"b", "c"}      # in both lists
    assert {h.chunk.chunk_id for h in fused[2:]} == {"a", "d"}      # in one list each
    assert [h.rank for h in fused] == [1, 2, 3, 4]


def test_a_very_high_rank_in_one_list_slightly_beats_a_middling_rank_in_both():
    fused = {h.chunk.chunk_id: h.score for h in rrf([ranking("a", "b", "c"), ranking("c", "b", "d")])}
    assert fused["c"] > fused["b"]                      # 1/61 + 1/63 is a hair above 2/62: RRF rewards a top rank


def test_scores_follow_the_formula():
    fused = {h.chunk.chunk_id: h.score for h in rrf([ranking("a", "b"), ranking("b")], k=60)}
    assert math.isclose(fused["a"], 1 / 61)
    assert math.isclose(fused["b"], 1 / 62 + 1 / 61)


def test_a_passage_found_by_only_one_retriever_is_kept():
    fused = rrf([ranking("a"), ranking("z")])
    assert {h.chunk.chunk_id for h in fused} == {"a", "z"}


def test_the_same_passage_is_not_listed_twice():
    fused = rrf([ranking("a", "b"), ranking("a", "b")])
    assert [h.chunk.chunk_id for h in fused] == ["a", "b"]


def test_empty_rankings_are_handled():
    assert rrf([]) == [] and rrf([[], []]) == []
    assert [h.chunk.chunk_id for h in rrf([ranking("a"), []])] == ["a"]


def test_a_larger_k_flattens_the_difference_between_ranks():
    steep = rrf([ranking("a", "b")], k=1)
    flat = rrf([ranking("a", "b")], k=1000)
    assert steep[0].score / steep[1].score > flat[0].score / flat[1].score


def test_hybrid_combines_what_meaning_and_words_each_find():
    chunks = [chunk("meaning", "tasks that depend on others"), chunk("words", "bellman ford shortest"),
              chunk("other", "unrelated filler text")]
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    vector = VectorIndex(chunks, matrix, EmbedConfig("plain", "m"))
    embed = lambda texts: [[1.0, 0.0]]                  # the question's meaning points at the first passage
    hybrid = HybridIndex(vector, BM25Index(chunks), pool=3)
    ids = [h.chunk.chunk_id for h in hybrid.ask("bellman ford", embed, k=3)]
    assert ids[0] in ("meaning", "words") and set(ids[:2]) == {"meaning", "words"}   # one from each retriever, on top


def test_hybrid_passes_the_exercise_filter_to_both_retrievers():
    chunks = [chunk("t", "merge sort"), chunk("e", "merge sort merge", kind="exercises")]
    vector = VectorIndex(chunks, np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32), EmbedConfig("plain", "m"))
    hybrid = HybridIndex(vector, BM25Index(chunks))
    ids = [h.chunk.chunk_id for h in hybrid.ask("merge sort", lambda t: [[1.0, 0.0]], k=5, kinds={"section", "intro"})]
    assert ids == ["t"]


def test_pool_limits_how_many_candidates_each_retriever_contributes():
    chunks = [chunk(f"c{i}", f"merge filler{i}") for i in range(6)]
    vector = VectorIndex(chunks, np.eye(6, dtype=np.float32), EmbedConfig("plain", "m"))
    hybrid = HybridIndex(vector, BM25Index(chunks), pool=2)
    assert len(hybrid.ask("merge", lambda t: [[1.0, 0, 0, 0, 0, 0]], k=10)) <= 4
