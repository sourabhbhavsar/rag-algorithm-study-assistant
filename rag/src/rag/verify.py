"""Check that the quote behind each claim is really in the passage the claim cites. Pure code: no model involved.

In the evidence format the model returns claims, each with the passage it comes from and an exact quote as proof.
Every claim is checked on its own, in this order:

  invalid_passage   the claim cites a passage number that was never in the prompt
  too_short         the quote has fewer than MIN_QUOTE_WORDS words, too little to prove anything
  quote_not_found   the quote does not appear in the passage it names (fabricated, or a copying slip: see near_miss)
  garbled           the quote is in the passage but is mostly symbols (a formula the PDF extraction scrambled)
  verified          the quote appears word for word in the passage and is mostly ordinary words

An answer is `fully_verified` when it has claims and every claim is verified. Any claim that is not verified fails the
whole answer, and `reason` says which claims failed and why, so "NOT VERIFIED" is never unexplained.

What this proves: the quoted words exist in the cited passage. What it cannot prove: that they support the claim, or
that they answer the question. A real but irrelevant quote passes; that is the job of the judge (next layer), which
reads each (claim, quote) pair.

Matching is strict on purpose (normalized exact substring). A fuzzy "near miss" ratio is recorded for quotes that
fail, so we can see whether strictness rejects honest copying slips before deciding to relax it.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from rag.generate import Answer, Claim

MIN_QUOTE_WORDS = 6
MIN_WORD_RATIO = 0.7                   # at least this share of a quote's tokens must be ordinary words
NEAR_MISS = 0.90                       # a failed quote this similar to some stretch of the passage is a near miss

STATUSES = ("verified", "quote_not_found", "too_short", "garbled", "invalid_passage")

ORDINARY_WORD = re.compile(r"[a-z]+(?:['\-][a-z]+)*")


def normalize(text: str) -> str:
    """Lowercase, straight quotes and dashes, no soft hyphens, single spaces: what the check compares."""
    text = unicodedata.normalize("NFKC", text).lower().replace("\u00ad", "")
    text = text.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-"})
    return re.sub(r"\s+", " ", text).strip()


def word_ratio(text: str) -> float:
    """Share of the text's tokens that are ordinary words (letters, with inner apostrophes or hyphens), once edge
    punctuation is stripped. A scrambled formula like 'Edit(i, j) = - 1) + 1' scores 0; a sentence scores 1."""
    tokens = [t.strip(".,;:!?\"'()[]") for t in normalize(text).split(" ")]
    tokens = [t for t in tokens if t]
    if not tokens:
        return 0.0
    ordinary = sum(1 for t in tokens if ORDINARY_WORD.fullmatch(t) and (len(t) > 1 or t in ("a", "i")))
    return ordinary / len(tokens)


def best_similarity(quote: str, passage: str) -> float:
    """How closely the quote matches the most similar stretch of the passage (1.0 = identical). Both are normalized."""
    words, n = passage.split(" "), len(quote.split(" "))
    if not words or n == 0:
        return 0.0
    best = 0.0
    for size in {max(1, n - 2), n, n + 2}:                     # windows a little shorter and longer than the quote
        for start in range(0, max(1, len(words) - size + 1)):
            window = " ".join(words[start:start + size])
            best = max(best, SequenceMatcher(None, quote, window).ratio())
    return best


@dataclass
class ClaimCheck:
    claim: str
    passage: int
    quote: str
    status: str                        # one of STATUSES
    near_miss: float | None = None     # similarity of the closest stretch, recorded for quotes that were not found


@dataclass
class Verification:
    claims: list[ClaimCheck] = field(default_factory=list)

    @property
    def fabricated(self) -> int:
        """Quotes that claim to be in a passage but are not."""
        return sum(1 for c in self.claims if c.status == "quote_not_found")

    @property
    def verified_claims(self) -> int:
        return sum(1 for c in self.claims if c.status == "verified")

    @property
    def fully_verified(self) -> bool:
        return bool(self.claims) and self.verified_claims == len(self.claims)

    @property
    def near_misses(self) -> int:
        return sum(1 for c in self.claims if c.status == "quote_not_found" and (c.near_miss or 0) >= NEAR_MISS)

    @property
    def reason(self) -> str:
        """Why the answer is or is not fully verified, in one line."""
        if not self.claims:
            return "the answer has no claims to check"
        if self.fully_verified:
            return f"all {len(self.claims)} claims are backed by a quote found in their passage"
        failed = [f"claim {i} ({c.status.replace('_', ' ')})" for i, c in enumerate(self.claims, start=1)
                  if c.status != "verified"]
        return f"{len(failed)} of {len(self.claims)} claims not verified: " + ", ".join(failed)

    def to_dict(self) -> dict:
        return {"fully_verified": self.fully_verified, "fabricated_quotes": self.fabricated,
                "near_misses": self.near_misses, "claims_verified": self.verified_claims, "claims": len(self.claims),
                "reason": self.reason,
                "claim_status": [c.status for c in self.claims],
                "checks": [{"passage": c.passage, "status": c.status,
                            "near_miss": None if c.near_miss is None else round(c.near_miss, 3),
                            "claim": c.claim[:160], "quote": c.quote[:160]} for c in self.claims]}


def check_claim(claim: Claim, answer: Answer) -> ClaimCheck:
    n = claim.passage

    def result(status: str, near: float | None = None) -> ClaimCheck:
        return ClaimCheck(claim.text, n, claim.quote, status, near)

    if not 1 <= n <= len(answer.hits):
        return result("invalid_passage")
    quote = normalize(claim.quote)
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return result("too_short")
    passage = normalize(answer.hits[n - 1].chunk.text)           # the passage text only, never its citation header
    if quote not in passage:
        return result("quote_not_found", best_similarity(quote, passage))
    if word_ratio(quote) < MIN_WORD_RATIO:
        return result("garbled")
    return result("verified")


def verify_answer(answer: Answer) -> Verification:
    """Check every claim of an evidence-format answer. An abstaining answer has no claims, so nothing to verify."""
    return Verification([check_claim(c, answer) for c in answer.claims])
