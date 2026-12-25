"""Turn a Setup into a working retriever. Every command (evaluate, ask, answer_eval) builds its pipeline here, so the
thing you evaluate is exactly the thing you ask.

    setup = get_setup("rerank")
    retriever = build_retriever(setup, open_db(), embed=partial(ollama_embed, model=setup.embedding_model))
    hits = retriever.retrieve("how does mergesort work", tracer=tracer)
"""
from __future__ import annotations

import sqlite3

from rag.bm25 import BM25Index
from rag.hybrid import HybridIndex
from rag.rerank import CrossEncoderScorer, RerankIndex
from rag.setups import Setup
from rag.store import content_hash, load_chunks
from rag.tracing import NULL_TRACER
from rag.vectors import VARIANTS, EmbedConfig, Hit, VectorIndex


class Retriever:
    """A setup, the index it describes, and the function that embeds questions. `retrieve` is the only call needed."""

    def __init__(self, setup: Setup, index, embed):
        self.setup, self.index, self.embed = setup, index, embed

    def retrieve(self, question: str, k: int | None = None, tracer=NULL_TRACER) -> list[Hit]:
        """The top k passages (default: the setup's k), with a traced `retrieve` step that holds the embedding and,
        for a reranker, the first-stage candidates and what the reranker moved."""
        k = k or self.setup.k

        def traced_embed(texts: list[str]):
            with tracer.span("embed_query") as span:
                vectors = self.embed(texts)
                span.set(text=texts[0], dimensions=len(vectors[0]))
            return vectors

        with tracer.span("retrieve", method=self.setup.retriever, k=k, exercises_excluded=not self.setup.exercises) as span:
            extra = {"tracer": tracer} if getattr(self.index, "accepts_tracer", False) else {}
            hits = self.index.ask(question, traced_embed, k=k, kinds=self.setup.kinds, **extra)
            span.set(chunk_ids=[h.chunk.chunk_id for h in hits], scores=[round(h.score, 4) for h in hits],
                     sections=[h.chunk.section_id for h in hits],
                     content_hashes=[content_hash(h.chunk)[:12] for h in hits])
        return hits


def build_retriever(setup: Setup, con: sqlite3.Connection, embed, scorers: dict | None = None, chat=None):
    """Load what the setup needs from the store. `scorers` caches reranker models so several setups share one.

    With `max_retries` above 0 the retriever is wrapped in the grade-and-retry loop (rag.corrective); `chat` is the
    model that grades and rewrites (default: the setup's own `llm`)."""
    retriever = _build_base(setup, con, embed, scorers)
    if setup.max_retries > 0:
        from rag.cache import make_chat
        from rag.corrective import CorrectiveRetriever, table_of_contents
        contents = table_of_contents(load_chunks(con, setup.strategy)) if setup.rewrite_with_contents else ""
        return CorrectiveRetriever(retriever, chat or make_chat(setup), contents)
    return retriever


def _build_base(setup: Setup, con: sqlite3.Connection, embed, scorers: dict | None) -> Retriever:
    chunks = load_chunks(con, setup.strategy)
    if not chunks:
        raise LookupError(f"No chunks for {setup.strategy!r}. Run: python -m rag.ingest --strategy {setup.strategy}")

    def vector() -> VectorIndex:
        config = EmbedConfig(**{**VARIANTS[setup.variant].__dict__, "model": setup.embedding_model})
        return VectorIndex.load(con, chunks, config)

    def lexical() -> BM25Index:
        return BM25Index(chunks, breadcrumb=setup.bm25_breadcrumb)

    if setup.retriever == "opensearch":
        from rag.opensearch_index import OpenSearchIndex, connect, index_name
        index = OpenSearchIndex(connect(), chunks, EmbedConfig(**{**VARIANTS[setup.variant].__dict__, "model": setup.embedding_model}),
                                mode=setup.opensearch_mode, index=index_name(setup.strategy, setup.variant),
                                pool=setup.pool, rrf_k=setup.rrf_k)
    elif setup.retriever == "vector":
        index = vector()
    elif setup.retriever == "bm25":
        index = lexical()
    elif setup.retriever == "hybrid":
        index = HybridIndex(vector(), lexical(), pool=setup.pool, rrf_k=setup.rrf_k)
    else:                                                          # rerank
        first = vector() if setup.first_stage == "vector" else HybridIndex(vector(), lexical(), setup.pool, setup.rrf_k)
        scorers = scorers if scorers is not None else {}
        if setup.reranker not in scorers:
            scorers[setup.reranker] = CrossEncoderScorer(setup.reranker)
        index = RerankIndex(first, scorers[setup.reranker], pool=setup.pool, breadcrumb=setup.rerank_breadcrumb)
    return Retriever(setup, index, embed)
