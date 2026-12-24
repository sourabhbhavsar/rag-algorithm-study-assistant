"""Reranking: a second model reads the question TOGETHER with each candidate passage and scores how well it answers.

Why a second stage at all:
  First stage (vector search, BM25, or both fused)  fast, because passage vectors / word counts are precomputed and the
                                                    question and passage are never looked at side by side.
  Reranker (a cross-encoder)                        accurate, because question and passage go through the network
                                                    as ONE input, so it can notice that "wait for others" fits a
                                                    passage about dependencies. Nothing about its score can be
                                                    precomputed, so it only runs on a short candidate list.

    question ─▶ first stage: top POOL candidates ─▶ cross-encoder scores each (question, passage) pair ─▶ re-sort ─▶ top k

A reranker can only reorder what the first stage found: a passage that is not in the pool can never be promoted.
The score is only used for ordering; its scale means nothing outside this question.
"""
from __future__ import annotations

from typing import Protocol

from rag.chunk import Chunk
from rag.tracing import NULL_TRACER
from rag.vectors import Hit

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Scorer(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]:
        """One relevance score per passage; a higher score means the passage answers the question better."""


class CrossEncoderScorer:
    """A dedicated reranking model, run locally with the sentence-transformers library.

    Install: pip install -e ".[rerank]". The first use downloads the model (about 90 MB for the default).
    Scores are remembered per (question, passage), so repeated evaluation runs do not pay for the same pair twice.
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER, max_length: int = 512, batch_size: int = 16):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError('reranking needs sentence-transformers: pip install -e ".[rerank]"') from exc
        self.model_name, self.batch_size = model_name, batch_size
        # Pinned to the CPU: on Apple Silicon PyTorch would otherwise use the GPU (MPS), which Ollama is also using to
        # write answers, and the two can stall each other. A small cross-encoder is fast enough on the CPU.
        self.model = CrossEncoder(model_name, max_length=max_length, device="cpu")   # longer text is cut at max_length tokens
        self.cache: dict[tuple[str, str], float] = {}

    def score(self, question: str, passages: list[str]) -> list[float]:
        missing = [p for p in dict.fromkeys(passages) if (question, p) not in self.cache]
        if missing:
            predicted = self.model.predict([(question, p) for p in missing], batch_size=self.batch_size,
                                           show_progress_bar=False)
            for passage, value in zip(missing, predicted):
                self.cache[(question, passage)] = float(value)
        return [self.cache[(question, p)] for p in passages]


def passage_text(chunk: Chunk, breadcrumb: bool = True) -> str:
    """What the reranker reads. The 'Chapter > Section' header gives it the context a bare chunk lacks."""
    return f"{chunk.breadcrumb}\n{chunk.text}" if breadcrumb else chunk.text


def rerank(question: str, hits: list[Hit], scorer: Scorer, breadcrumb: bool = True) -> list[Hit]:
    """Re-sort hits by the scorer. Ties keep their first-stage order."""
    if not hits:
        return []
    scores = scorer.score(question, [passage_text(h.chunk, breadcrumb) for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [Hit(rank=r, score=float(scores[i]), chunk=hits[i].chunk) for r, i in enumerate(order, start=1)]


class RerankIndex:
    """Any first-stage index plus a reranker, behind the same `ask` call as the others, so they can be swapped."""

    accepts_tracer = True                  # tells Retriever it may pass a tracer to `ask`

    def __init__(self, first_stage, scorer: Scorer, pool: int = 20, breadcrumb: bool = True):
        self.first_stage, self.scorer, self.pool, self.breadcrumb = first_stage, scorer, pool, breadcrumb

    def ask(self, question: str, embed, k: int = 5, kinds: set[str] | None = None, tracer=NULL_TRACER) -> list[Hit]:
        with tracer.span("first_stage", pool=self.pool) as span:
            candidates = self.first_stage.ask(question, embed, k=self.pool, kinds=kinds)
            span.set(chunk_ids=[h.chunk.chunk_id for h in candidates], scores=[round(h.score, 4) for h in candidates])
        with tracer.span("rerank", model=getattr(self.scorer, "model_name", None), candidates=len(candidates)) as span:
            reranked = rerank(question, candidates, self.scorer, self.breadcrumb)
            before = {h.chunk.chunk_id: h.rank for h in candidates}
            span.set(chunk_ids=[h.chunk.chunk_id for h in reranked], scores=[round(h.score, 4) for h in reranked],
                     from_rank=[before[h.chunk.chunk_id] for h in reranked])      # where each one stood before
        return reranked[:k]
