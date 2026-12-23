import math

import numpy as np

from rag.chunk import Chunk
from rag.evalset import Question
from rag.evaluate import (QueryCache, first_hit_rank, mrr, recall_at, run_one, separation)
from rag.vectors import EmbedConfig, Hit, VectorIndex


def chunk(cid, section, kind="section", touches=None):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id=section,
                 section_title="T", kind=kind, advanced=False, printed_start=1, printed_end=1, text=cid, words=1,
                 touches=touches or [section])


def hits_for(*chunks):
    return [Hit(rank=i, score=1 - i / 10, chunk=c) for i, c in enumerate(chunks, 1)]


def test_first_hit_rank_uses_section_of_the_chunk():
    hits = hits_for(chunk("a", "1.1"), chunk("b", "2.3"), chunk("c", "2.3"))
    assert first_hit_rank(hits, ("2.3",)) == 2
    assert first_hit_rank(hits, ("9.9",)) is None


def test_chunk_overlapping_a_gold_section_counts():
    hits = hits_for(chunk("a", "1.1", touches=["1.1", "1.2"]))
    assert first_hit_rank(hits, ("1.2",)) == 1


def test_recall_and_mrr():
    ranks = [1, 3, None, 6]
    assert recall_at(ranks, 1) == 0.25
    assert recall_at(ranks, 5) == 0.5
    assert math.isclose(mrr(ranks), (1 + 1 / 3 + 1 / 6) / 4)
    assert recall_at([], 5) == 0.0


def test_separation_is_one_when_scores_split_cleanly_and_half_when_tied():
    assert separation([0.8, 0.7], [0.5, 0.4]) == 1.0
    assert separation([0.5], [0.5]) == 0.5
    assert separation([0.4], [0.9]) == 0.0
    assert math.isnan(separation([0.5], []))


def test_query_cache_embeds_each_text_once():
    calls = []

    def fake(texts):
        calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    cache = QueryCache(fake)
    assert cache(["aa", "b", "aa"]) == [[2.0], [1.0], [2.0]]
    cache(["aa", "b"])
    assert calls == [["aa", "b"]]


def test_run_one_scores_answerable_and_uncovered_questions():
    chunks = [chunk("x", "1.1"), chunk("y", "2.1"), chunk("z", "2.x", kind="exercises")]
    matrix = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32)
    index = VectorIndex(chunks, matrix, EmbedConfig("t", "m"))
    vectors = {"find x": [1.0, 0.0], "find y": [0.0, 1.0], "nothing": [0.6, 0.6]}
    embed = lambda texts: [vectors[t] for t in texts]
    qs = [Question("a", "definition", "find x", ("1.1",), evidence="x"),
          Question("b", "definition", "find y", ("2.x",), evidence="y"),
          Question("c", "not_covered", "nothing", (), absent=("q",))]
    with_ex = run_one(index, "structure", "plain", qs, embed, exercises=True)
    assert with_ex.ranks["a"] == 1
    assert with_ex.ranks["b"] in (1, 2)             # chunks y and z tie, so either order is fine
    without_ex = run_one(index, "structure", "plain", qs, embed, exercises=False)
    assert without_ex.ranks["b"] is None            # its only gold section is Exercises, which is filtered out
    assert set(with_ex.top_scores) == {"a", "b", "c"}
