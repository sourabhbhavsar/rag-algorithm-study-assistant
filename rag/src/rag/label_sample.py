"""Pick claims for you to label by hand, so we can later measure whether a judge model agrees with a human.

    python -m rag.label_sample                  # sample from the answers of the default evidence setup
    python -m rag.label_sample rerank-evidence  # or name the setup

Reads data/derived/answers-<setup>.jsonl (written by `rag.answer_eval`) and writes two files next to it:
  labels.md        what you read and fill in: for each item the question, one claim and its quote
  labels-key.json  what you must NOT look at while labelling: the question id, type and which answers were abstentions

Only claims whose quote passed the existence check are sampled. Those are the ones a judge will be asked about, and
they include answers to questions the book does not cover (a real quote that answers nothing).

Fill in the line `label:` under each item with one of
  supported       the quote really says what the claim says
  not_supported   the quote is real and on topic, but does not back this claim
  irrelevant      the quote does not help answer the question at all
(single letters s / n / i work too). Both files contain book text, so they stay out of Git.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from rag.evalset import DEFAULT_QUESTIONS, load_questions
from rag.generate import Answer, Claim
from rag.store import load_chunks, open_db
from rag.vectors import Hit
from rag.verify import check_claim

ANSWERS_DIR = Path(__file__).resolve().parents[2] / "data" / "derived"
DEFAULT_SETUP = "rerank-evidence"
SEED = 7
PER_UNCOVERED_QUESTION = 2           # claims taken from each answered not-covered question
TOTAL = 20

LABELS = {"supported": "supported", "s": "supported", "not_supported": "not_supported", "n": "not_supported",
          "irrelevant": "irrelevant", "i": "irrelevant"}

HEADER = """# Labels

For each item, read the question, the claim and the quote, and fill in the `label:` line with one of:

  supported       the quote really says what the claim says
  not_supported   the quote is real and on topic, but does not back this claim
  irrelevant      the quote does not help answer the question at all

(s / n / i also work). Judge the quote alone: ignore what you know about the topic from elsewhere.
This file contains book text and stays out of Git.
"""


def read_answers(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verified_claims(rows: list[dict], chunks: dict) -> list[dict]:
    """Every claim of every answer whose quote passed the existence check, with where it came from."""
    found = []
    for row in rows:
        hits = [Hit(rank=i, score=0.0, chunk=chunks[cid]) for i, cid in enumerate(row["sources"], start=1)]
        for index, c in enumerate(row.get("claims", [])):
            claim = Claim(c["claim"], c["passage"], c["quote"])
            check = check_claim(claim, Answer(row["question"], row["answer"], hits, "grounded", [claim], "evidence"))
            if check.status == "verified":
                found.append({"question_id": row["id"], "question": row["question"], "claim_index": index,
                              "claim": claim.text, "quote": claim.quote,
                              "citation": hits[claim.passage - 1].chunk.citation})
    return found


def choose(candidates: list[dict], uncovered_ids: set[str], total: int = TOTAL, seed: int = SEED) -> list[dict]:
    """A few claims from each answered not-covered question, then claims from different covered questions, one per
    question, until `total`. Shuffled, so the order gives nothing away."""
    rng = random.Random(seed)
    chosen = []
    for qid in sorted(uncovered_ids):
        own = [c for c in candidates if c["question_id"] == qid]
        chosen += rng.sample(own, min(PER_UNCOVERED_QUESTION, len(own)))
    by_question: dict[str, list[dict]] = {}
    for c in candidates:
        if c["question_id"] not in uncovered_ids:
            by_question.setdefault(c["question_id"], []).append(c)
    ids = sorted(by_question)
    rng.shuffle(ids)
    for qid in ids[: max(0, total - len(chosen))]:
        chosen.append(rng.choice(by_question[qid]))
    rng.shuffle(chosen)
    return chosen


def render(items: list[dict]) -> str:
    blocks = [HEADER]
    for n, it in enumerate(items, start=1):
        blocks.append(f"## L{n:02d}\nQuestion: {it['question']}\nClaim: {it['claim']}\nQuote: \"{it['quote']}\"\n"
                      f"Source: {it['citation']}\nlabel: \n")
    return "\n".join(blocks)


def read_labels(text: str) -> dict[str, str]:
    """{item id: label} from a filled-in labels.md. Unfilled items are left out; an unknown label raises ValueError."""
    labels = {}
    for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        item_id = block.split("\n", 1)[0].strip()
        match = re.search(r"^label:[ \t]*(\S*)", block, flags=re.MULTILINE)
        value = match.group(1).lower() if match else ""
        if not value:
            continue
        if value not in LABELS:
            raise ValueError(f"{item_id}: unknown label {value!r} (use supported, not_supported or irrelevant)")
        labels[item_id] = LABELS[value]
    return labels


def read_items(text: str) -> dict[str, dict[str, str]]:
    """{item id: {question, claim, quote}} from labels.md, so the judge can be run on exactly what was labelled."""
    items = {}
    pattern = re.compile(r"^Question: (.*?)\nClaim: (.*?)\nQuote: \"(.*?)\"\nSource:", re.MULTILINE | re.DOTALL)
    for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        match = pattern.search(block)
        if match:
            items[block.split("\n", 1)[0].strip()] = dict(zip(("question", "claim", "quote"), match.groups()))
    return items


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    setup = args[0] if args else DEFAULT_SETUP
    source = ANSWERS_DIR / f"answers-{setup}.jsonl"
    labels_path, key_path = ANSWERS_DIR / "labels.md", ANSWERS_DIR / "labels-key.json"
    if not source.exists():
        print(f"{source.name} not found: run `python -m rag.answer_eval --setup {setup}` first")
        return 1
    if labels_path.exists():
        print(f"{labels_path.name} already exists; delete it first if you really want a new sample (your labels are in it)")
        return 1

    chunks = {c.chunk_id: c for c in load_chunks(open_db(), "structure")}
    rows = read_answers(source)
    questions = {q.id: q for q in load_questions(DEFAULT_QUESTIONS)}
    uncovered = {r["id"] for r in rows if not questions[r["id"]].covered and r.get("claims")}
    items = choose(verified_claims(rows, chunks), uncovered)

    labels_path.write_text(render(items), encoding="utf-8")
    key = {f"L{n:02d}": {"question_id": it["question_id"], "claim_index": it["claim_index"],
                         "type": questions[it["question_id"]].type, "covered": questions[it["question_id"]].covered}
           for n, it in enumerate(items, start=1)}
    key_path.write_text(json.dumps({"setup": setup, "seed": SEED, "items": key}, indent=1), encoding="utf-8")
    print(f"wrote {len(items)} items to {labels_path}\nfill in the `label:` lines. Do not open {key_path.name} until you are done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
