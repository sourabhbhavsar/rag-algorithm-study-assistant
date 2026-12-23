"""R3: score retrieval on the labelled questions, for every chunking strategy and embedding variant.

    python -m rag.evaluate                                # all 3 strategies x 3 variants, exercises in and out
    python -m rag.evaluate --strategy structure --variant prefix
    python -m rag.evaluate --save                         # also write eval/results/r3.json

What is measured (answerable questions only):
  recall@k  the share of questions where a chunk from a gold section is among the top k
  MRR       mean of 1/rank of the first such chunk (0 when none is in the top K_MAX)
A chunk counts as a hit when the section it starts in, or any section it overlaps, is a gold section. The overlap rule
is fair to the recursive and fixed baselines: a chunk that overlaps a gold section does contain that section's text.

Not-covered questions have no gold. For them we record the best score, to see whether covered and not-covered
questions can be told apart by score alone.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from rag.chunk import STRATEGIES, Chunk
from rag.embed import DEFAULT_MODEL, ollama_embed
from rag.evalset import DEFAULT_QUESTIONS, Question, load_questions
from rag.store import DEFAULT_DB, load_chunks, open_db
from rag.vectors import VARIANTS, EmbedConfig, Hit, VectorIndex

KS = (1, 3, 5, 10)
K_MAX = max(KS)
TEXT_KINDS = {"section", "intro"}                 # everything except the Exercises chunks
RESULTS = Path(__file__).resolve().parents[2] / "eval" / "results" / "r3.json"


def sections_of(chunk: Chunk) -> set[str]:
    return set(chunk.touches) | {chunk.section_id}


def first_hit_rank(hits: list[Hit], gold: tuple[str, ...]) -> int | None:
    """Rank (1-based) of the first chunk that belongs to a gold section, or None."""
    wanted = set(gold)
    for hit in hits:
        if sections_of(hit.chunk) & wanted:
            return hit.rank
    return None


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


def separation(covered_scores: list[float], uncovered_scores: list[float]) -> float:
    """Share of (covered, not-covered) pairs where the covered question's best score is higher. 1.0 means a score
    threshold could separate the two groups perfectly; 0.5 means the score says nothing."""
    pairs = [(c, u) for c in covered_scores for u in uncovered_scores]
    if not pairs:
        return float("nan")
    return sum(1.0 if c > u else 0.5 if c == u else 0.0 for c, u in pairs) / len(pairs)


@dataclass
class RunResult:
    strategy: str
    variant: str
    exercises: bool
    ranks: dict[str, int | None]                  # question id -> rank of first gold hit (answerable questions)
    top_scores: dict[str, float]                  # question id -> best score (all questions)
    types: dict[str, str]
    covered: dict[str, bool]

    @property
    def label(self) -> str:
        return f"{self.strategy}/{self.variant}/{'ex-in' if self.exercises else 'ex-out'}"

    def all_ranks(self) -> list[int | None]:
        return list(self.ranks.values())

    def recall(self, k: int, qtype: str | None = None) -> float:
        ranks = [r for q, r in self.ranks.items() if qtype is None or self.types[q] == qtype]
        return recall_at(ranks, k)

    def mrr(self) -> float:
        return mrr(self.all_ranks())

    def separation(self) -> float:
        cov = [s for q, s in self.top_scores.items() if self.covered[q]]
        unc = [s for q, s in self.top_scores.items() if not self.covered[q]]
        return separation(cov, unc)

    def to_dict(self) -> dict:
        return {"strategy": self.strategy, "variant": self.variant, "exercises": self.exercises,
                "recall": {str(k): round(self.recall(k), 4) for k in KS}, "mrr": round(self.mrr(), 4),
                "separation": round(self.separation(), 4),
                "recall_at_5_by_type": {t: round(self.recall(5, t), 4) for t in sorted(set(self.types.values()))
                                        if t != "not_covered"},
                "ranks": self.ranks, "top_scores": {q: round(s, 4) for q, s in self.top_scores.items()}}


class QueryCache:
    """Embed each distinct query text once, however many indexes use it."""

    def __init__(self, embed: Callable[[list[str]], list[list[float]]]):
        self.embed, self.cache = embed, {}

    def __call__(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            for t, v in zip(missing, self.embed(missing)):
                self.cache[t] = v
        return [self.cache[t] for t in texts]


def run_one(index: VectorIndex, strategy: str, variant: str, questions: list[Question], embed,
            exercises: bool) -> RunResult:
    kinds = None if exercises else TEXT_KINDS
    ranks: dict[str, int | None] = {}
    top: dict[str, float] = {}
    for q in questions:
        hits = index.ask(q.question, embed, k=K_MAX, kinds=kinds)
        top[q.id] = hits[0].score if hits else float("-inf")
        if q.covered:
            ranks[q.id] = first_hit_rank(hits, q.gold)
    return RunResult(strategy, variant, exercises, ranks, top, {q.id: q.type for q in questions},
                     {q.id: q.covered for q in questions})


def table(results: list[RunResult]) -> str:
    head = f"{'index':<36}" + "".join(f"{'R@' + str(k):>7}" for k in KS) + f"{'MRR':>8}{'separ.':>8}"
    lines = [head, "-" * len(head)]
    for r in results:
        lines.append(f"{r.label:<36}" + "".join(f"{r.recall(k):>7.2f}" for k in KS)
                     + f"{r.mrr():>8.3f}{r.separation():>8.2f}")
    return "\n".join(lines)


def by_type_table(results: list[RunResult]) -> str:
    types = sorted({t for r in results for t in r.types.values() if t != "not_covered"})
    head = f"{'recall@5 by question type':<36}" + "".join(f"{t[:9]:>10}" for t in types)
    lines = [head, "-" * len(head)]
    for r in results:
        lines.append(f"{r.label:<36}" + "".join(f"{r.recall(5, t):>10.2f}" for t in types))
    return "\n".join(lines)


def misses(result: RunResult, questions: list[Question], k: int = 5) -> list[str]:
    out = []
    for q in questions:
        if q.covered:
            rank = result.ranks[q.id]
            if rank is None or rank > k:
                out.append(f"  {q.id} [{q.type}] rank {rank or '>' + str(K_MAX)}  gold {list(q.gold)}  {q.question}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    ap.add_argument("--variant", choices=[*VARIANTS, "all"], default="all")
    ap.add_argument("--exercises", choices=["both", "in", "out"], default="both")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--misses", metavar="LABEL", help="list the questions missed in top 5 for one index, e.g. structure/plain/ex-in")
    ap.add_argument("--save", action="store_true", help=f"write the results to {RESULTS.name}")
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    con = open_db(args.db)
    embed = QueryCache(partial(ollama_embed, model=args.model))
    strategies = list(STRATEGIES) if args.strategy == "all" else [args.strategy]
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    modes = {"both": [True, False], "in": [True], "out": [False]}[args.exercises]

    results: list[RunResult] = []
    try:
        for strategy in strategies:
            chunks = load_chunks(con, strategy)
            for name in variants:
                config = EmbedConfig(**{**VARIANTS[name].__dict__, "model": args.model})
                index = VectorIndex.load(con, chunks, config)
                for exercises in modes:
                    results.append(run_one(index, strategy, name, questions, embed, exercises))
    except LookupError as exc:
        print(exc)
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running?")
        return 1

    n_cov = sum(q.covered for q in questions)
    print(f"{n_cov} answerable questions, {len(questions) - n_cov} not covered; hit = chunk from a gold section\n")
    print(table(results), "\n")
    print(by_type_table(results))
    if args.misses:
        match = [r for r in results if r.label == args.misses]
        if not match:
            print(f"\nno run labelled {args.misses!r}; labels: {', '.join(r.label for r in results)}")
        else:
            print(f"\nmissed in the top 5 by {args.misses}:")
            print("\n".join(misses(match[0], questions)) or "  none")
    if args.save:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps([r.to_dict() for r in results], indent=1), encoding="utf-8")
        print(f"\nsaved {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
