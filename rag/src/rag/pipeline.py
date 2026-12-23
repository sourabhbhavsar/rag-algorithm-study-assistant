"""The online path of the system, one function per way of answering, with every step traced.

    question ─▶ embed_query ─▶ retrieve ─▶ build_prompt ─▶ generate ─▶ verify ─▶ Answer

`ask.py` and `answer_eval.py` both call these, so a question asked from the command line and one asked by the
evaluation leave the same kind of trace. Pass a `Tracer` to record it; the default records nothing.
"""
from __future__ import annotations

import numpy as np

from rag.generate import Answer, Chat, closed_book_messages, grounded_messages
from rag.store import content_hash
from rag.tracing import NULL_TRACER
from rag.vectors import VectorIndex


def stats_of(chat: Chat) -> dict:
    """Token counts and timings the chat function remembered from its last call (empty for a fake)."""
    return dict(getattr(chat, "last_stats", {}) or {})


def answer_question(question: str, index: VectorIndex, embed, chat: Chat, tracer=NULL_TRACER, k: int = 5,
                    kinds: set[str] | None = None, tags: dict | None = None) -> Answer:
    """Retrieve the top k passages and answer from them only."""
    tags = {"mode": "grounded", "question": question, "k": k, "variant": index.config.name, **(tags or {})}
    with tracer.trace(**tags):
        with tracer.span("embed_query") as span:
            text = index.config.query_text(question)
            vector = np.asarray(embed([text]), dtype=np.float32)[0]
            span.set(text=text, dimensions=int(vector.shape[0]))

        with tracer.span("retrieve", k=k, exercises_excluded=kinds is not None) as span:
            hits = index.search(vector, k=k, kinds=kinds)
            span.set(chunk_ids=[h.chunk.chunk_id for h in hits], scores=[round(h.score, 4) for h in hits],
                     sections=[h.chunk.section_id for h in hits],
                     content_hashes=[content_hash(h.chunk)[:12] for h in hits])

        with tracer.span("build_prompt") as span:
            messages = grounded_messages(question, hits)
            span.set(messages=messages, prompt_chars=sum(len(m["content"]) for m in messages))

        with tracer.span("generate") as span:
            text = chat(messages)
            span.set(output=text, **stats_of(chat))

        with tracer.span("verify") as span:
            answer = Answer(question, text.strip(), hits, "grounded")
            span.set(cited=answer.cited, invalid_citations=answer.invalid_citations, abstained=answer.abstained,
                     cited_chunks=[hit.chunk.chunk_id for _, hit in answer.sources()])
    return answer


def answer_without_book(question: str, chat: Chat, tracer=NULL_TRACER, tags: dict | None = None) -> Answer:
    """The closed-book baseline: no retrieval, the model answers from memory."""
    with tracer.trace(**{"mode": "closed-book", "question": question, **(tags or {})}):
        with tracer.span("build_prompt") as span:
            messages = closed_book_messages(question)
            span.set(messages=messages)
        with tracer.span("generate") as span:
            text = chat(messages)
            span.set(output=text, **stats_of(chat))
    return Answer(question, text.strip(), [], "closed-book")
