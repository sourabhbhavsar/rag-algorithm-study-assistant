"""Hybrid search: run vector search and BM25 side by side and merge the two rankings.

Why merge by RANK and not by score: a vector score is a cosine (about 0.5 to 0.9) and a BM25 score is open-ended
(0 to 20 or more). Adding them would let one scale swamp the other. Ranks are comparable, so we use them.

Reciprocal rank fusion (RRF):   fused(passage) = sum over each ranking that contains it of  1 / (k + rank)
  - a passage ranked high in BOTH lists collects two large terms and rises to the top
  - a passage found by only one list still gets a share, so neither retriever can veto the other
  - k (60 is the common default) flattens the curve: the gap between rank 1 and rank 2 stays small
"""
from __future__ import annotations

from rag.bm25 import BM25Index
from rag.vectors import Hit, VectorIndex

RRF_K = 60


def rrf(rankings: list[list[Hit]], k: int = RRF_K) -> list[Hit]:
    """Merge ranked lists of hits into one list, best first. Passages are matched by chunk id."""
    fused: dict[str, float] = {}
    chunks = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + position)
            chunks.setdefault(cid, hit.chunk)
    ordered = sorted(fused, key=lambda cid: -fused[cid])           # ties keep first-seen order (sorted is stable)
    return [Hit(rank=r, score=fused[cid], chunk=chunks[cid]) for r, cid in enumerate(ordered, start=1)]


class HybridIndex:
    """Vector search plus BM25 behind the same `ask` call as either of them, so they can be swapped."""

    def __init__(self, vector: VectorIndex, lexical: BM25Index, pool: int = 20, rrf_k: int = RRF_K):
        self.vector, self.lexical, self.pool, self.rrf_k = vector, lexical, pool, rrf_k

    def ask(self, question: str, embed, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        """Take the top `pool` from each retriever, merge them with RRF, return the best k."""
        by_meaning = self.vector.ask(question, embed, k=self.pool, kinds=kinds)
        by_words = self.lexical.search(question, k=self.pool, kinds=kinds)
        return rrf([by_meaning, by_words], self.rrf_k)[:k]
