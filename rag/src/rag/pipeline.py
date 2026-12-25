"""The online path of the system, one function per way of answering, with every step traced.

    question ─▶ retrieve ─▶ build_prompt ─▶ generate ─▶ verify ─▶ Answer
                (embed_query, and for a reranker first_stage + rerank, are steps inside retrieve)

`ask.py` and `answer_eval.py` both call these, so a question asked from the command line and one asked by the
evaluation leave the same kind of trace. Each trace carries the full setup, so it describes the pipeline that made it.
Pass a `Tracer` to record it; the default records nothing.
"""
from __future__ import annotations

from rag.generate import (EVIDENCE_SCHEMA, NOT_COVERED, Answer, Chat, answer_from_reply, closed_book_messages,
                          grounded_messages)
from rag.tracing import NULL_TRACER
from rag.verify import verify_answer


def stats_of(chat: Chat) -> dict:
    """Token counts and timings the chat function remembered from its last call (empty for a fake)."""
    return dict(getattr(chat, "last_stats", {}) or {})


def answer_question(question: str, retriever, chat: Chat, tracer=NULL_TRACER, tags: dict | None = None) -> Answer:
    """Retrieve passages with the retriever's setup and answer from them only."""
    setup = retriever.setup
    tags = {"mode": "grounded", "question": question, "setup": setup.name, "setup_config": setup.to_dict(),
            **(tags or {})}
    with tracer.trace(**tags):
        hits = retriever.retrieve(question, tracer=tracer)

        outcome = getattr(retriever, "last_outcome", None)          # set by a corrective retriever, else absent
        rounds = outcome.rounds if outcome else 0
        gave_up = bool(outcome and outcome.gave_up)
        if gave_up and setup.abstain_when_unsure:
            # The grader judged the passages insufficient after every retry: do not write an answer from them.
            with tracer.span("generate") as span:
                span.set(skipped="the retrieved passages were judged insufficient", rounds=rounds)
            return Answer(question, NOT_COVERED, hits, "grounded", format=setup.answer_format,
                          retrieval_rounds=rounds, gave_up=True)

        evidence_format = setup.answer_format == "evidence"
        with tracer.span("build_prompt") as span:
            messages = grounded_messages(question, hits, setup.answer_format, setup.passage_format)
            span.set(messages=messages, prompt_chars=sum(len(m["content"]) for m in messages),
                     answer_format=setup.answer_format)

        with tracer.span("generate") as span:
            reply = chat(messages, schema=EVIDENCE_SCHEMA) if evidence_format else chat(messages)
            span.set(output=reply, **stats_of(chat))

        with tracer.span("verify") as span:
            answer = answer_from_reply(question, reply, hits, setup.answer_format)
            span.set(cited=answer.cited, invalid_citations=answer.invalid_citations, abstained=answer.abstained,
                     cited_chunks=[hit.chunk.chunk_id for _, hit in answer.sources()])
            if evidence_format:
                span.set(format_error=answer.format_error)
                if not answer.abstained and not answer.format_error:
                    check = verify_answer(answer)
                    report = check.to_dict()
                    span.set(fully_verified=check.fully_verified, fabricated_quotes=check.fabricated,
                             near_misses=check.near_misses, claim_status=report["claim_status"],
                             verification_reason=check.reason, checks=report["checks"])
    answer.retrieval_rounds, answer.gave_up = rounds, gave_up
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
