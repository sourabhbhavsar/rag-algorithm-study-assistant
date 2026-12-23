import numpy as np

from rag.chunk import Chunk
from rag.rerank import RerankIndex, passage_text, rerank
from rag.vectors import EmbedConfig, Hit, VectorIndex


def chunk(cid, text, section="1.1"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=6, chapter_title="Depth-First Search", section_id=section,
                 section_title="Topological Sort", kind="section", advanced=False, printed_start=1, printed_end=1,
                 text=text, words=len(text.split()), touches=[section])


def hits(*chunks):
    return [Hit(rank=i, score=1.0 - i / 10, chunk=c) for i, c in enumerate(chunks, start=1)]


class KeywordScorer:
    """A stand-in model: a passage scores by how many words it shares with the question. Records what it was shown."""

    def __init__(self):
        self.seen = []

    def score(self, question, passages):
        self.seen.append((question, list(passages)))
        words = set(question.lower().split())
        return [float(len(words & set(p.lower().split()))) for p in passages]


def test_the_reranker_can_promote_a_passage_the_first_stage_ranked_low():
    first = hits(chunk("a", "scheduling classes greedy"), chunk("b", "ordering with dependencies topological"))
    reranked = rerank("ordering dependencies", first, KeywordScorer(), breadcrumb=False)
    assert [h.chunk.chunk_id for h in reranked] == ["b", "a"]
    assert [h.rank for h in reranked] == [1, 2]


def test_the_scorer_receives_the_question_and_every_passage_together():
    scorer = KeywordScorer()
    rerank("my question", hits(chunk("a", "one"), chunk("b", "two")), scorer, breadcrumb=False)
    assert scorer.seen == [("my question", ["one", "two"])]


def test_ties_keep_the_first_stage_order():
    reranked = rerank("zzz", hits(chunk("a", "x"), chunk("b", "y"), chunk("c", "z")), KeywordScorer(), breadcrumb=False)
    assert [h.chunk.chunk_id for h in reranked] == ["a", "b", "c"]


def test_nothing_to_rerank_is_fine():
    assert rerank("q", [], KeywordScorer()) == []


def test_the_breadcrumb_gives_the_reranker_the_section_context():
    c = chunk("a", "plain body text")
    assert passage_text(c, breadcrumb=False) == "plain body text"
    assert passage_text(c) == "Depth-First Search > 1.1 Topological Sort\nplain body text"


def test_rerank_index_takes_a_pool_from_the_first_stage_then_returns_k():
    chunks = [chunk(f"c{i}", f"word{i} filler") for i in range(6)]
    vector = VectorIndex(chunks, np.eye(6, dtype=np.float32), EmbedConfig("plain", "m"))
    embed = lambda texts: [[1.0, 0.9, 0.8, 0.7, 0.6, 0.5]]            # first stage order: c0, c1, c2, ...
    index = RerankIndex(vector, KeywordScorer(), pool=4, breadcrumb=False)
    out = index.ask("word3 please", embed, k=2)
    assert len(out) == 2
    assert out[0].chunk.chunk_id == "c3"                                 # promoted from 4th to 1st
    assert "c4" not in {h.chunk.chunk_id for h in index.ask("word5", embed, k=6)}   # outside the pool: never found


def test_a_passage_outside_the_pool_cannot_be_promoted():
    chunks = [chunk(f"c{i}", f"word{i}") for i in range(4)]
    vector = VectorIndex(chunks, np.eye(4, dtype=np.float32), EmbedConfig("plain", "m"))
    index = RerankIndex(vector, KeywordScorer(), pool=2, breadcrumb=False)
    ids = [h.chunk.chunk_id for h in index.ask("word3", lambda t: [[1.0, 0.8, 0.2, 0.1]], k=4)]
    assert ids == ["c0", "c1"] and "c3" not in ids
