"""Measure how well the judge model agrees with the hand labels, before anyone relies on its verdicts.

    python -m rag.judge_eval                  # judge with the default model (see rag.judge.DEFAULT_JUDGE)
    python -m rag.judge_eval qwen2.5:14b      # or name another local Ollama model

Runs the judge on every item you labelled in data/derived/labels.md and prints
  agreement   how many verdicts equal the label
  matrix      rows = the label, columns = the judge's verdict (where the mistakes are)
  mistakes    each disagreement with the judge's one-line reason, so you can see who is right

Reading it: 16 of 20 means the judge disagrees on one item in five; a verdict from it is a hint to look at, not a fact.
Numbers (no book text) go to eval/results/judge-<model>.json. The labels were written by Claude and Sourabh, not by a
panel of experts, so "agreement" means "agrees with these labels".
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from rag.generate import Chat, ModelTimeout, OllamaChat
from rag.judge import DEFAULT_JUDGE, LABELS, Verdict, judge_claim
from rag.label_sample import ANSWERS_DIR, read_items, read_labels

RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval" / "results"


def agreement(pairs: list[tuple[str, str | None]]) -> float:
    """Share of (label, verdict) pairs where the two are equal."""
    return sum(1 for label, verdict in pairs if label == verdict) / len(pairs) if pairs else float("nan")


def confusion(pairs: list[tuple[str, str | None]]) -> dict[str, dict[str, int]]:
    """{label: {verdict: count}}; a verdict that could not be read is counted as 'unreadable'."""
    matrix = {label: Counter() for label in LABELS}
    for label, verdict in pairs:
        matrix[label][verdict or "unreadable"] += 1
    return {label: dict(counts) for label, counts in matrix.items()}


def recall(matrix: dict[str, dict[str, int]]) -> dict[str, float]:
    """For each label: of the items you gave it, how many the judge also gave it."""
    return {label: (row.get(label, 0) / sum(row.values()) if sum(row.values()) else float("nan"))
            for label, row in matrix.items()}


def table(matrix: dict[str, dict[str, int]]) -> str:
    cols = list(LABELS) + ["unreadable"]
    corner = "label \\ judge"
    lines = [f"{corner:<16}" + "".join(f"{c:>15}" for c in cols)]
    for label in LABELS:
        lines.append(f"{label:<16}" + "".join(f"{matrix[label].get(c, 0):>15}" for c in cols))
    return "\n".join(lines)


def run(items: dict[str, dict], labels: dict[str, str], chat: Chat) -> dict[str, Verdict]:
    verdicts = {}
    for n, item_id in enumerate(sorted(labels), start=1):
        item = items[item_id]
        try:
            verdicts[item_id] = judge_claim(item["question"], item["claim"], item["quote"], chat)
        except ModelTimeout as exc:
            verdicts[item_id] = Verdict(None, error=str(exc))
        v = verdicts[item_id]
        mark = "ok  " if v.label == labels[item_id] else "DIFF"
        print(f"{n:>3}/{len(labels)} {item_id} {mark} label={labels[item_id]:<13} judge={v.label}", flush=True)
    return verdicts


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    model = args[0] if args else DEFAULT_JUDGE
    path = ANSWERS_DIR / "labels.md"
    if not path.exists():
        print("no labels.md: run `python -m rag.label_sample` and label it first")
        return 1
    text = path.read_text(encoding="utf-8")
    try:
        labels, items = read_labels(text), read_items(text)
    except ValueError as exc:
        print(exc)
        return 1
    if not labels:
        print("labels.md has no labels filled in")
        return 1

    print(f"judge {model} on {len(labels)} labelled items")
    try:
        verdicts = run(items, labels, OllamaChat(model, timeout=300, max_tokens=300))
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running, and was `ollama pull {model}` done?")
        return 1

    pairs = [(labels[i], verdicts[i].label) for i in sorted(labels)]
    matrix = confusion(pairs)
    print(f"\nagreement {sum(l == v for l, v in pairs)} of {len(pairs)} ({agreement(pairs):.0%})\n\n{table(matrix)}")
    print("\nrecall per label: " + ", ".join(f"{k} {v:.0%}" for k, v in recall(matrix).items()))
    wrong = [i for i in sorted(labels) if verdicts[i].label != labels[i]]
    if wrong:
        print("\nmistakes:")
        for i in wrong:
            v = verdicts[i]
            print(f"  {i}: label {labels[i]}, judge {v.label}. {v.error or v.reason}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"judge-{model.replace(':', '-').replace('/', '-')}.json"
    out.write_text(json.dumps({"judge": model, "agreement": agreement(pairs), "confusion": matrix,
                               "recall": recall(matrix),
                               "per_item": {i: {"label": labels[i], "judge": verdicts[i].label} for i in sorted(labels)},
                               "labelled_by": "Claude, with Sourabh on L01, L02, L03, L14, L17"}, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
