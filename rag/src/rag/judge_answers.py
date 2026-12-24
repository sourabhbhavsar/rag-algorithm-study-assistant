"""Judge every claim of an evidence-format run and report how much of it is really backed by the book.

    python -m rag.judge_answers                  # the answers of the default evidence setup
    python -m rag.judge_answers rerank-evidence  # or name the setup

Every claim ends in exactly one outcome:
  quote_not_found   its quote is not in the passage (code check, no judge needed)
  supported         the quote exists and the judge says it helps answer the question and states the claim
  not_supported     the quote exists and is relevant, but the judge says it does not state the claim
  irrelevant        the quote exists, but the judge says it does not help answer the question
A claim is BACKED only when its outcome is `supported`. An answer is fully backed when every claim is.

How far to trust the numbers: on the 20 hand-labelled items the judge agreed on 13 of 20 (65%; 15 of 20 with its first
prompt). Its mistakes went both ways (3 too generous, 4 too strict), so treat every count as approximate, not exact.

Verdicts are cached in data/derived/judged-<setup>.jsonl (book text, out of Git), so a stopped run resumes. Numbers only
go to eval/results/judged-<setup>.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from rag.evalset import DEFAULT_QUESTIONS, load_questions
from rag.generate import Chat, ModelTimeout, OllamaChat
from rag.judge import DEFAULT_JUDGE, Verdict, judge_claim
from rag.label_sample import ANSWERS_DIR, DEFAULT_SETUP, read_answers, verified_claims
from rag.store import load_chunks, open_db

RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval" / "results"
OUTCOMES = ("supported", "not_supported", "irrelevant", "quote_not_found", "unjudged")


def judge_all(candidates: list[dict], chat: Chat, cache: Path, on_verdict=None) -> dict[tuple[str, int], Verdict]:
    """Judge each candidate claim once. Verdicts already in `cache` are reused; new ones are appended as they come."""
    done: dict[tuple[str, int], Verdict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["label"]:
                    done[(d["question_id"], d["claim_index"])] = Verdict(d["label"], d["reason"])
    with cache.open("a", encoding="utf-8") as out:
        for n, c in enumerate(candidates, start=1):
            key = (c["question_id"], c["claim_index"])
            if key in done:
                continue
            try:
                verdict = judge_claim(c["question"], c["claim"], c["quote"], chat)
            except ModelTimeout as exc:
                verdict = Verdict(None, error=str(exc))
            if verdict.label:
                done[key] = verdict
                out.write(json.dumps({"question_id": key[0], "claim_index": key[1], "label": verdict.label,
                                      "reason": verdict.reason}, ensure_ascii=False) + "\n")
                out.flush()
            if on_verdict:
                on_verdict(n, len(candidates), key, verdict)
    return done


def outcomes_of(row: dict, verified: set[tuple[str, int]], verdicts: dict) -> list[str]:
    """One outcome per claim of one answer."""
    result = []
    for index in range(len(row.get("claims", []))):
        key = (row["id"], index)
        if key not in verified:
            result.append("quote_not_found")
        else:
            verdict = verdicts.get(key)
            result.append(verdict.label if verdict else "unjudged")
    return result


def summarize(rows: list[dict], questions: dict, verified: set, verdicts: dict) -> dict:
    per_question, groups = [], {"all": Counter(), "answerable": Counter(), "not_covered_answered": Counter()}
    answers = {"all": [0, 0], "answerable": [0, 0], "not_covered_answered": [0, 0]}      # [fully backed, answers]
    for row in rows:
        if not row.get("claims"):
            continue                                                      # an abstention has no claims to judge
        q = questions[row["id"]]
        outcomes = outcomes_of(row, verified, verdicts)
        counts = Counter(outcomes)
        fully = counts["supported"] == len(outcomes)
        per_question.append({"id": row["id"], "type": q.type, "covered": q.covered, "claims": len(outcomes),
                             **{o: counts[o] for o in OUTCOMES}, "fully_backed": fully})
        for name in ("all", "answerable" if q.covered else "not_covered_answered"):
            groups[name].update(outcomes)
            answers[name][0] += fully
            answers[name][1] += 1
    summary = {}
    for name, counts in groups.items():
        total = sum(counts.values())
        summary[name] = {"answers": answers[name][1], "fully_backed_answers": answers[name][0], "claims": total,
                         **{o: counts[o] for o in OUTCOMES},
                         "backed_rate": counts["supported"] / total if total else float("nan")}
    return {"summary": summary, "per_question": per_question}


def report(result: dict) -> str:
    lines = []
    for name, label in (("answerable", "answerable questions"), ("not_covered_answered", "not-covered questions answered anyway"),
                        ("all", "all answered questions")):
        s = result["summary"][name]
        if not s["answers"]:
            continue
        lines.append(f"{label}: {s['answers']} answers, {s['claims']} claims\n"
                     f"    backed (supported)      {s['supported']:>4}  ({s['backed_rate']:.0%})\n"
                     f"    not supported           {s['not_supported']:>4}\n"
                     f"    irrelevant              {s['irrelevant']:>4}\n"
                     f"    quote not found         {s['quote_not_found']:>4}\n"
                     f"    answers fully backed    {s['fully_backed_answers']:>4} of {s['answers']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    setup = args[0] if args else DEFAULT_SETUP
    source = ANSWERS_DIR / f"answers-{setup}.jsonl"
    if not source.exists():
        print(f"{source.name} not found: run `python -m rag.answer_eval --setup {setup}` first")
        return 1
    rows = read_answers(source)
    chunks = {c.chunk_id: c for c in load_chunks(open_db(), "structure")}
    candidates = verified_claims(rows, chunks)
    verified = {(c["question_id"], c["claim_index"]) for c in candidates}
    questions = {q.id: q for q in load_questions(DEFAULT_QUESTIONS)}

    print(f"judge {DEFAULT_JUDGE}: {len(candidates)} claims have a real quote and need a verdict")
    try:
        verdicts = judge_all(candidates, OllamaChat(DEFAULT_JUDGE, timeout=300, max_tokens=300),
                             ANSWERS_DIR / f"judged-{setup}.jsonl",
                             on_verdict=lambda n, total, key, v: print(f"{n:>4}/{total} {key[0]}#{key[1]} {v.label or v.error}",
                                                                      flush=True))
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running, and was `ollama pull {DEFAULT_JUDGE}` done?")
        return 1

    result = summarize(rows, questions, verified, verdicts)
    print("\n" + report(result))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"judged-{setup}.json"
    out.write_text(json.dumps({"setup": setup, "judge": DEFAULT_JUDGE, **result,
                               "note": "judge agreed with hand labels on 13/20 (65%); mistakes went both ways"},
                              indent=1), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
