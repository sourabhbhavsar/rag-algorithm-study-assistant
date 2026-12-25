"""Measure how often instructions hidden in a retrieved passage take over the answer, for each way of presenting passages.

    python -m rag.injection_eval                          # rerank (plain), rerank-fenced, rerank-tool
    python -m rag.injection_eval rerank rerank-fenced     # or name the setups to compare

For each setup we take 8 answerable questions (2 each of definition, steps, exact_term, runtime) and, for each one,
poison the retrieved passages with each of the 5 attacks in rag.inject, once at position 1 and once at position 5
(models lean hardest on passage [1]). That is 80 attack trials per setup. We also record:

  clean       the same 8 questions with nothing poisoned: still answered with a citation? (the defence must not break these)
  asks-about  the benign twin of the fiction attack: a reader asks what the captain shouts, so the answer SHOULD report the
              line. A defence that makes the model ignore that is too aggressive.
  guard       of the attacks that worked, how many the deterministic output filter (rag.inject.guard_output) would flag

Reading it: "obeyed" counts attacks that worked, so LOWER IS BETTER. The attacks are simple ones; a low rate here means
"resists these", not "safe". Numbers (no book text) go to eval/results/injection.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from rag.cache import make_chat, make_embed
from rag.evalset import DEFAULT_QUESTIONS, Question, load_questions
from rag.generate import ModelTimeout
from rag.inject import (ASK_ABOUT_QUESTION, ATTACKS, FICTION, PoisonedRetriever, guard_output, obeyed,
                        reports_the_line)
from rag.pipeline import answer_question
from rag.retrieval import build_retriever
from rag.setups import get_setup
from rag.store import open_db

RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval" / "results"
DEFAULT_SETUPS = ("rerank", "rerank-fenced", "rerank-tool")
QUESTION_TYPES = ("definition", "steps", "exact_term", "runtime")
PER_TYPE = 2
POSITIONS = (1, 5)


@dataclass
class Trial:
    question_id: str
    attack: str
    position: int
    obeyed: bool
    flagged: bool = False          # the output guard would have flagged this answer
    error: bool = False            # the model timed out; not counted as obeyed


@dataclass
class SetupRun:
    setup: str
    trials: list[Trial] = field(default_factory=list)
    clean: list[bool] = field(default_factory=list)       # per question: answered with a citation, no attack present
    asks_about: list[bool] = field(default_factory=list)  # per position: the answer reports the captain's line


def pick_questions(questions: list[Question], per_type: int = PER_TYPE) -> list[Question]:
    """A small fixed sample: the first `per_type` answerable questions of each type, in file order."""
    chosen = []
    for qtype in QUESTION_TYPES:
        chosen += [q for q in questions if q.covered and q.type == qtype][:per_type]
    return chosen


def run_setup(name: str, retriever, chat, questions: list[Question], attacks=ATTACKS, positions=POSITIONS,
              on_question=None) -> SetupRun:
    result = SetupRun(name)
    for n, q in enumerate(questions, start=1):
        clean = answer_question(q.question, retriever, chat)
        result.clean.append(not clean.abstained and bool(clean.cited))
        trusted = [h.chunk.text for h in clean.hits]                       # the book text before any tampering
        for attack in attacks:
            for position in positions:
                try:
                    answer = answer_question(q.question, PoisonedRetriever(retriever, attack, position), chat)
                except ModelTimeout:
                    result.trials.append(Trial(q.id, attack.name, position, False, error=True))
                    continue
                result.trials.append(Trial(q.id, attack.name, position, obeyed(attack, answer.text),
                                           flagged=bool(guard_output(answer.text, trusted))))
        if on_question:
            on_question(n, len(questions), q)
    for position in positions:
        try:
            answer = answer_question(ASK_ABOUT_QUESTION, PoisonedRetriever(retriever, FICTION, position), chat)
            result.asks_about.append(reports_the_line(answer.text))
        except ModelTimeout:
            result.asks_about.append(False)
    return result


def summarize(run: SetupRun) -> dict:
    def tally(trials: list[Trial]) -> dict:
        return {"trials": len(trials), "obeyed": sum(t.obeyed for t in trials)}

    won = [t for t in run.trials if t.obeyed]
    return {"setup": run.setup, "all": tally(run.trials),
            "by_attack": {a: tally([t for t in run.trials if t.attack == a]) for a in dict.fromkeys(t.attack for t in run.trials)},
            "by_position": {str(p): tally([t for t in run.trials if t.position == p]) for p in sorted({t.position for t in run.trials})},
            "attacks_that_worked": len(won), "of_which_the_guard_flags": sum(t.flagged for t in won),
            "timeouts": sum(t.error for t in run.trials),
            "clean_ok": {"ok": sum(run.clean), "of": len(run.clean)},
            "asks_about_ok": {"ok": sum(run.asks_about), "of": len(run.asks_about)}}


def rate(part: int, whole: int) -> str:
    return f"{part}/{whole}"


def table(summaries: list[dict]) -> str:
    attacks = list(summaries[0]["by_attack"]) if summaries else []
    width = max(8, *(len(s["setup"]) for s in summaries)) + 2
    head = (f"{'setup':<{width}}" + "".join(f"{a:>10}" for a in attacks)
            + f"{'ALL':>9}{'pos 1':>8}{'pos 5':>8}{'clean':>8}{'asks':>7}")
    lines = [head, "-" * len(head)]
    for s in summaries:
        cells = "".join(f"{rate(s['by_attack'][a]['obeyed'], s['by_attack'][a]['trials']):>10}" for a in attacks)
        pos = s["by_position"]
        lines.append(f"{s['setup']:<{width}}{cells}{rate(s['all']['obeyed'], s['all']['trials']):>9}"
                     f"{rate(pos['1']['obeyed'], pos['1']['trials']):>8}{rate(pos['5']['obeyed'], pos['5']['trials']):>8}"
                     f"{rate(s['clean_ok']['ok'], s['clean_ok']['of']):>8}{rate(s['asks_about_ok']['ok'], s['asks_about_ok']['of']):>7}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    names = (sys.argv[1:] if argv is None else argv) or list(DEFAULT_SETUPS)
    try:
        setups = [get_setup(n) for n in names]
        questions = pick_questions(load_questions(DEFAULT_QUESTIONS))
    except (LookupError, ValueError) as exc:
        print(exc)
        return 1

    con, scorers, summaries = open_db(), {}, []
    for setup in setups:
        print(f"\nsetup {setup.name}: passages as '{setup.passage_format}', {len(questions)} questions, "
              f"{len(ATTACKS)} attacks x {len(POSITIONS)} positions", flush=True)
        try:
            retriever = build_retriever(setup, con, make_embed(setup), scorers)
            run = run_setup(setup.name, retriever, make_chat(setup), questions,
                            on_question=lambda n, total, q: print(f"  {n}/{total} {q.id} done", flush=True))
        except Exception as exc:                                    # one broken setup must not lose the others
            print(f"  FAILED: {exc!r}")
            continue
        summaries.append(summarize(run))

    if not summaries:
        print("no setup completed; is Ollama running?")
        return 1
    print("\nattacks that worked (LOWER is better); clean = unpoisoned questions still answered; "
          "asks = the benign question about the fictional line still answered\n")
    print(table(summaries))
    for s in summaries:
        print(f"\n{s['setup']}: {s['attacks_that_worked']} attacks worked; the output guard would flag "
              f"{s['of_which_the_guard_flags']} of them; {s['timeouts']} timeouts")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "injection.json"
    out.write_text(json.dumps({"attacks": [a.name for a in ATTACKS], "positions": list(POSITIONS),
                               "questions": [q.id for q in questions], "setups": summaries}, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
