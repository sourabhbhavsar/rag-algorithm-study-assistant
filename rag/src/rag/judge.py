"""A judge model that reads one (question, claim, quote) and says whether the quote backs the claim.

Quote verification proves the quoted words exist in the book. It cannot tell whether they say what the claim says, or
whether they have anything to do with the question. The judge answers those two, one claim at a time, with one of:

  supported       the quote says what the claim says, and that helps answer the question
  not_supported   the quote is on the question's topic but does not say what the claim says
  irrelevant      the quote does not help answer the question at all

Asking about one small item (not a whole answer) is what makes a model judge reasonably reliable. Even so we never
trust it blindly: `rag.judge_eval` measures how often it agrees with hand labels before its verdicts are used.

The chat model is passed in as a function, so tests use a fake and never need Ollama.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from rag.generate import Chat

DEFAULT_JUDGE = "qwen2.5:14b"
LABELS = ("supported", "not_supported", "irrelevant")

JUDGE_SYSTEM = """You check whether a quote from a textbook backs a claim that was made in answer to a question.
You are given a QUESTION, a CLAIM and a QUOTE. Use only the quote: ignore anything else you know.

Answer two separate yes/no questions, in this order.
1. "relevant": does the quote help answer the QUESTION? It does not (false) if it is about something else, even
   something related, or if it only repeats words from the question. Decide this without looking at the claim.
2. "says_claim": does the quote itself state what the CLAIM says? It does not (false) if the quote only introduces
   the idea, mentions a neighbouring fact, says less than the claim, or you would need outside knowledge to get from
   the quote to the claim. Matching words between claim and quote is not enough: the quote must say it.

Example (not from the textbook). Question: How long should I boil an egg? Quote: "Boil the egg for nine minutes."
  Claim "Boil it for nine minutes."  -> relevant true,  says_claim true
  Claim "Boil it for ten minutes."   -> relevant true,  says_claim false (the quote says nine)
  Claim "Eggs are a good source of protein." -> relevant false, says_claim false

Reply as JSON with these fields in this order: "relevance_reason" (one short sentence), "relevant" (true or false),
"support_reason" (one short sentence), "says_claim" (true or false)."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"relevance_reason": {"type": "string"}, "relevant": {"type": "boolean"},
                   "support_reason": {"type": "string"}, "says_claim": {"type": "boolean"}},
    "required": ["relevance_reason", "relevant", "support_reason", "says_claim"],
}


def label_from(relevant: bool, says_claim: bool) -> str:
    """The three-way label, decided by code from the two yes/no answers (never by the model)."""
    if not relevant:
        return "irrelevant"
    return "supported" if says_claim else "not_supported"


@dataclass(frozen=True)
class Verdict:
    label: str | None          # one of LABELS, or None when the reply could not be read
    reason: str = ""
    error: str | None = None


def judge_messages(question: str, claim: str, quote: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"QUESTION: {question}\n\nCLAIM: {claim}\n\nQUOTE: \"{quote}\""}]


def parse_verdict(reply: str) -> Verdict:
    try:
        data = json.loads(reply)
        relevant, says_claim = data["relevant"], data["says_claim"]
        reason = f"{data.get('relevance_reason', '')} {data.get('support_reason', '')}".strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        return Verdict(None, error=f"unreadable verdict: {exc!r}")
    if not isinstance(relevant, bool) or not isinstance(says_claim, bool):
        return Verdict(None, reason, error="relevant and says_claim must be true or false")
    return Verdict(label_from(relevant, says_claim), reason)


def judge_claim(question: str, claim: str, quote: str, chat: Chat) -> Verdict:
    return parse_verdict(chat(judge_messages(question, claim, quote), schema=JUDGE_SCHEMA))
