"""The R3 question set: loading it and checking that its labels agree with the book.

Each answerable question names its gold section(s) and one `evidence` term that must literally appear in at least one
gold section. Each not-covered question lists `absent` terms that must not appear anywhere in the book. The check
catches wrong labels before they pollute the scores.

    python -m rag.evalset            # validate against data/derived/chunks.sqlite
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_QUESTIONS = Path(__file__).resolve().parents[2] / "eval" / "questions.jsonl"
TYPES = {"definition", "steps", "runtime", "paraphrase", "exact_term", "multi_section", "vague", "why", "not_covered"}


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    gold: tuple[str, ...]
    evidence: str = ""
    absent: tuple[str, ...] = field(default_factory=tuple)

    @property
    def covered(self) -> bool:
        return bool(self.gold)


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[Question]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["type"] not in TYPES:
            raise ValueError(f"line {n}: unknown type {d['type']!r}")
        out.append(Question(d["id"], d["type"], d["question"], tuple(d["gold"]), d.get("evidence", ""),
                            tuple(d.get("absent", ()))))
    ids = [q.id for q in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return out


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def validate(questions: list[Question], con: sqlite3.Connection, strategy: str = "structure") -> list[str]:
    """Problems found, as readable strings (empty list = the labels agree with the book)."""
    section_text: dict[str, str] = {}
    for sec, text in con.execute("SELECT section_id, text FROM chunks WHERE strategy = ?", (strategy,)):
        section_text[sec] = section_text.get(sec, "") + " " + squash(text)
    whole_book = " ".join(section_text.values())

    problems = []
    for q in questions:
        if q.covered:
            missing = [s for s in q.gold if s not in section_text]
            if missing:
                problems.append(f"{q.id}: gold section(s) {missing} do not exist")
                continue
            if not q.evidence:
                problems.append(f"{q.id}: answerable question has no evidence term")
            elif not any(squash(q.evidence) in section_text[s] for s in q.gold):
                problems.append(f"{q.id}: evidence {q.evidence!r} not found in gold sections {list(q.gold)}")
        else:
            if not q.absent:
                problems.append(f"{q.id}: not-covered question has no absent terms")
            for term in q.absent:
                if squash(term) in whole_book:
                    where = sorted(s for s, t in section_text.items() if squash(term) in t)
                    problems.append(f"{q.id}: term {term!r} IS in the book ({', '.join(where[:5])})")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="data/derived/chunks.sqlite")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    args = ap.parse_args()
    qs = load_questions(args.questions)
    counts: dict[str, int] = {}
    for q in qs:
        counts[q.type] = counts.get(q.type, 0) + 1
    print(f"{len(qs)} questions: " + ", ".join(f"{t} {n}" for t, n in sorted(counts.items())))
    problems = validate(qs, sqlite3.connect(args.db))
    for p in problems:
        print("  PROBLEM", p)
    print("labels agree with the book" if not problems else f"{len(problems)} problem(s)")


if __name__ == "__main__":
    main()
