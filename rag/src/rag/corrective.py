"""Corrective retrieval: a quality inspector for the passages, with a bounded retry.

    question ─▶ retrieve ─▶ grade ─▶ good enough? ─yes─▶ passages go on to the answer step
                              │no
                              ▼
                  rewrite into book-style queries ─▶ retrieve each ─▶ merge (RRF) ─▶ grade again
                  (at most `max_retries` times; then give up and the answer step says NOT COVERED)

Why: vector search and the reranker cannot bridge a vocabulary gap ("tasks must wait for others" vs the book's
"topological sort"). A model that knows the book's vocabulary can write the query the book would answer.

The grader looks at the passages BEFORE any answer is written, so a failure costs one cheap call, not a wrong answer.
The rewrite is only asked for when grading fails, so questions that already work are never touched.

Both helper calls fail open: if the model times out or replies with something unreadable, we keep the passages we have
and carry on (the answer step still has its own NOT COVERED escape). Only an explicit "insufficient" after all the
retries makes the pipeline abstain.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from rag.generate import Chat, ModelTimeout, passages_block
from rag.hybrid import rrf
from rag.tracing import NULL_TRACER
from rag.vectors import Hit

MAX_QUERIES = 2

REWRITE_SYSTEM = """You help search a textbook on algorithms (Jeff Erickson, "Algorithms").
The search works best when the query uses the textbook's own vocabulary.
Given a QUESTION, write two different short search queries (at most eight words each) in that vocabulary:
algorithm names, data structure names, technical terms and phrases like a section title, not the asker's casual wording.
If earlier queries are listed, they found nothing useful: write queries that use different terms from all of them.
Reply as JSON: {"queries": ["first query", "second query"]}."""

REWRITE_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                  "required": ["queries"]}

GRADE_SYSTEM = """You inspect search results for a question about algorithms.
You are given a QUESTION and numbered PASSAGES from a textbook. Decide whether the search found the right part of the book.
"sufficient" is true if at least one passage is about the subject the question asks about (the algorithm, data
structure or problem it names or describes), even if no passage states the full answer in so many words: a later step
writes the answer, so you only judge whether the right material is here.
It is false only if none of the passages is about the subject of the question.
When unsure, answer true: a wrong "false" wastes a retry, and a passage on the right subject is enough.
Reply as JSON with these fields in this order: "reason" (one short sentence), "sufficient" (true or false)."""

GRADE_SCHEMA = {"type": "object",
                "properties": {"reason": {"type": "string"}, "sufficient": {"type": "boolean"}},
                "required": ["reason", "sufficient"]}


@dataclass(frozen=True)
class Grade:
    sufficient: bool | None            # None when the grader could not be read: the caller must not treat it as "no"
    reason: str = ""
    error: str | None = None


@dataclass
class Outcome:
    """What happened during the last `retrieve`: read by the pipeline and the evaluation."""
    sufficient: bool | None = None     # the final grade; False means we gave up
    rounds: int = 0                    # rewrites that were needed (0 = the first retrieval was good enough)
    queries: list[str] = field(default_factory=list)       # every rewritten query tried, in order

    @property
    def gave_up(self) -> bool:
        return self.sufficient is False


def grade_messages(question: str, hits: list[Hit]) -> list[dict]:
    return [{"role": "system", "content": GRADE_SYSTEM},
            {"role": "user", "content": f"QUESTION: {question}\n\nPASSAGES:\n\n{passages_block(hits)}"}]


def parse_grade(reply: str) -> Grade:
    try:
        data = json.loads(reply)
        sufficient, reason = data["sufficient"], str(data.get("reason", "")).strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        return Grade(None, error=f"unreadable grade: {exc!r}")
    if not isinstance(sufficient, bool):
        return Grade(None, reason, error="sufficient must be true or false")
    return Grade(sufficient, reason)


CONTENTS_NOTE = """

Here is the textbook's table of contents. The best query is often the title of the section that would answer the
question, optionally with one key term. When a title fits the question, use its words; never invent a section title.

{contents}"""


def table_of_contents(chunks: list) -> str:
    """The book's chapters and section titles, one per line, built from the stored chunks (exercises left out)."""
    lines, seen = [], set()
    for c in chunks:
        if c.kind == "intro" and ("chapter", c.chapter) not in seen:
            seen.add(("chapter", c.chapter))
            lines.append(f"Chapter {c.chapter}: {c.chapter_title}")
        elif c.kind == "section" and c.section_id not in seen:
            seen.add(c.section_id)
            lines.append(f"  {c.section_id} {c.section_title}")
    return "\n".join(lines)


def rewrite_messages(question: str, tried: list[str], contents: str = "") -> list[dict]:
    earlier = "\n".join(f"- {q}" for q in tried[1:])
    note = f"\n\nEarlier queries that failed:\n{earlier}" if earlier else ""
    system = REWRITE_SYSTEM + (CONTENTS_NOTE.format(contents=contents) if contents else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": f"QUESTION: {question}{note}"}]


def parse_queries(reply: str, tried: list[str]) -> list[str]:
    """Up to MAX_QUERIES usable queries: non-empty strings that are not repeats of anything already tried."""
    try:
        raw = json.loads(reply)["queries"]
        candidates = [q.strip() for q in raw if isinstance(q, str)]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return []
    seen = {q.lower() for q in tried}
    fresh = []
    for q in candidates:
        if q and q.lower() not in seen:
            fresh.append(q)
            seen.add(q.lower())
    return fresh[:MAX_QUERIES]


class CorrectiveRetriever:
    """Wraps a Retriever: same `retrieve` call, plus the grade-and-retry loop. `last_outcome` says what happened."""

    def __init__(self, base, chat: Chat, contents: str = ""):
        """`contents`: the book's table of contents, shown to the rewriter so it can use the book's own titles."""
        self.base, self.chat, self.contents = base, chat, contents
        self.setup, self.index, self.embed = base.setup, base.index, base.embed
        self.last_outcome = Outcome()

    def retrieve(self, question: str, k: int | None = None, tracer=NULL_TRACER) -> list[Hit]:
        k = k or self.setup.k
        outcome = Outcome()
        with tracer.span("corrective", max_retries=self.setup.max_retries) as span:
            rankings = [self.base.retrieve(question, k=k, tracer=tracer)]
            hits, tried = rankings[0], [question]
            while True:
                grade = self._grade(question, hits[:self.setup.k], outcome.rounds, tracer)
                outcome.sufficient = grade.sufficient
                if grade.sufficient is not False or outcome.rounds >= self.setup.max_retries:
                    break
                outcome.rounds += 1
                fresh = self._rewrite(question, tried, outcome.rounds, tracer)
                if fresh is None:                                  # the model timed out: not a verdict, so fail open
                    outcome.sufficient = None
                    break
                if not fresh:
                    break                                          # nothing new to try: the verdict stands
                tried += fresh
                outcome.queries += fresh
                rankings += [self.base.retrieve(q, k=k, tracer=tracer) for q in fresh]
                hits = rrf(rankings)[:k]
            span.set(sufficient=outcome.sufficient, rounds=outcome.rounds, queries=outcome.queries,
                     chunk_ids=[h.chunk.chunk_id for h in hits])
        self.last_outcome = outcome
        return hits

    def _grade(self, question: str, hits: list[Hit], round_: int, tracer) -> Grade:
        with tracer.span("grade", round=round_) as span:
            try:
                grade = parse_grade(self.chat(grade_messages(question, hits), schema=GRADE_SCHEMA))
            except ModelTimeout as exc:
                grade = Grade(None, error=str(exc))
            span.set(sufficient=grade.sufficient, reason=grade.reason, error=grade.error)
        return grade

    def _rewrite(self, question: str, tried: list[str], round_: int, tracer) -> list[str] | None:
        """New queries to try; an empty list if the model gave nothing usable; None if it timed out."""
        with tracer.span("rewrite", round=round_) as span:
            try:
                fresh = parse_queries(self.chat(rewrite_messages(question, tried, self.contents), schema=REWRITE_SCHEMA),
                                      tried)
            except ModelTimeout as exc:
                fresh = None
                span.set(error=str(exc))
            span.set(queries=fresh)
        return fresh
