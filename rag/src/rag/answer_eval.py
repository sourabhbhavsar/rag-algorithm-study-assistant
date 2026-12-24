"""Score the grounded answers on the labelled questions, with no judge model: only what code can check.

    python -m rag.answer_eval                       # all questions, with the default setup in eval/setups.json
    python -m rag.answer_eval --setup vector        # a different setup, to compare answers with and without reranking
    python -m rag.answer_eval --ids q39,q51         # just those questions
    python -m rag.answer_eval --save                # also write eval/results/answers-<setup>.json (numbers only)

For every question we retrieve the setup's top passages, ask the model to answer from them, then check:
  abstained         the answer is NOT COVERED
  cites             how many distinct passages it cites; invalid = numbers that were never in the prompt
  retrieved_gold    retrieval put a gold section in the prompt (separates retrieval failures from answer failures)
  cited_gold        a passage the answer cites is from a gold section (a cheap proxy for "built on the right place")

Reading the summary:
  - not-covered questions: the answer should abstain
  - answerable questions with the gold section retrieved: the answer should not abstain and should cite it
  - answerable questions WITHOUT the gold section retrieved: a confident answer here is "grounded but wrong"
Answer text goes to data/derived/answers-<setup>.jsonl (it contains book text, so it stays out of Git).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from rag.cache import default_cache, make_chat, make_embed, report as cache_report
from rag.evalset import DEFAULT_QUESTIONS, Question, load_questions
from rag.evaluate import sections_of
from rag.generate import Answer, Chat, ModelTimeout
from rag.pipeline import answer_question
from rag.retrieval import build_retriever
from rag.setups import get_setup
from rag.store import open_db
from rag.tracing import DEFAULT_TRACES, NULL_TRACER, Tracer
from rag.verify import verify_answer

RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval" / "results"
ANSWERS_DIR = Path(__file__).resolve().parents[2] / "data" / "derived"


@dataclass
class AnswerScore:
    id: str
    type: str
    covered: bool
    abstained: bool
    cited: int
    invalid: int
    retrieved_gold: bool
    cited_gold: bool
    verified: bool | None = None       # evidence format: every citation backed by a real quote (None = not checked)
    fabricated: int = 0                # evidence format: quotes that are not in the passage they claim to come from
    near_misses: int = 0               # ...of which this many almost match (a copying slip, not an invention)
    format_error: bool = False         # evidence format: the reply could not be read as the required JSON
    claims: int = 0                    # evidence format: how many claims the answer made...
    claims_verified: int = 0           # ...and how many of them have a quote found in their passage
    rounds: int = 0                    # corrective retrieval: rewrites this question needed (0 = first retrieval was good)
    gave_up: bool = False              # corrective retrieval: the grader said no after every retry, so we abstained


def score_answer(question: Question, answer: Answer) -> AnswerScore:
    gold = set(question.gold)
    retrieved_gold = any(sections_of(h.chunk) & gold for h in answer.hits)
    cited_gold = any(sections_of(hit.chunk) & gold for _, hit in answer.sources())
    score = AnswerScore(question.id, question.type, question.covered, answer.abstained, len(answer.cited),
                        len(answer.invalid_citations), retrieved_gold, cited_gold,
                        rounds=answer.retrieval_rounds, gave_up=answer.gave_up)
    if answer.format == "evidence":
        if answer.format_error:
            score.format_error = True
        elif not answer.abstained:
            check = verify_answer(answer)
            score.verified, score.fabricated, score.near_misses = check.fully_verified, check.fabricated, check.near_misses
            score.claims, score.claims_verified = len(check.claims), check.verified_claims
    return score


def rate(part: int, whole: int) -> float:
    return part / whole if whole else float("nan")


def summarize(scores: list[AnswerScore]) -> dict:
    answerable = [s for s in scores if s.covered]
    uncovered = [s for s in scores if not s.covered]
    found = [s for s in answerable if s.retrieved_gold]            # gold section was in the prompt
    missed = [s for s in answerable if not s.retrieved_gold]       # retrieval failed
    answered = [s for s in scores if not s.abstained]
    return {
        "questions": len(scores),
        "not_covered": {"n": len(uncovered), "abstained": sum(s.abstained for s in uncovered),
                        "abstain_rate": rate(sum(s.abstained for s in uncovered), len(uncovered))},
        "answerable": {"n": len(answerable), "wrongly_abstained": sum(s.abstained for s in answerable)},
        "gold_retrieved": {"n": len(found), "abstained": sum(s.abstained for s in found),
                           "cited_gold": sum(s.cited_gold for s in found),
                           "cited_gold_rate": rate(sum(s.cited_gold for s in found), len(found))},
        "gold_missed": {"n": len(missed), "confident_answers": sum(not s.abstained for s in missed),
                        "abstained": sum(s.abstained for s in missed)},
        "citations": {"answers_without_citation": sum(1 for s in answered if s.cited == 0),
                      "answers_with_invalid_citation": sum(1 for s in answered if s.invalid > 0),
                      "answers": len(answered)},
        "verification": verification_summary(scores),
        "retry": retry_summary(scores),
    }


def retry_summary(scores: list[AnswerScore]) -> dict:
    """Corrective retrieval only: how often the grader sent retrieval back, and whether giving up was right."""
    retried = [s for s in scores if s.rounds > 0]
    return {"questions_retried": len(retried), "rounds": sum(s.rounds for s in scores),
            "retried_and_found_gold": sum(1 for s in retried if s.retrieved_gold and s.covered),
            "retried_answerable": sum(1 for s in retried if s.covered),
            "gave_up": sum(s.gave_up for s in scores),
            "gave_up_on_answerable": sum(1 for s in scores if s.gave_up and s.covered),
            "gave_up_on_not_covered": sum(1 for s in scores if s.gave_up and not s.covered)}


def verification_summary(scores: list[AnswerScore]) -> dict:
    """Evidence format only: how many answers had every citation backed by a real quote. Empty for the prose format."""
    checked = [s for s in scores if s.verified is not None]
    return {"answers_checked": len(checked), "fully_verified": sum(bool(s.verified) for s in checked),
            "claims": sum(s.claims for s in checked), "claims_verified": sum(s.claims_verified for s in checked),
            "with_fabricated_quote": sum(1 for s in checked if s.fabricated > 0),
            "near_misses": sum(s.near_misses for s in checked),
            "cited_gold_and_verified": sum(1 for s in checked if s.cited_gold and s.verified),
            "cited_gold_not_verified": sum(1 for s in checked if s.cited_gold and not s.verified),
            "format_errors": sum(s.format_error for s in scores)}


def report(summary: dict) -> str:
    nc, an, gr, gm, ci = (summary[k] for k in ("not_covered", "answerable", "gold_retrieved", "gold_missed", "citations"))
    lines = [
        f"{summary['questions']} questions ({an['n']} answerable, {nc['n']} not covered)",
        "",
        f"not covered       abstained on {nc['abstained']} of {nc['n']}",
        f"answerable        wrongly abstained on {an['wrongly_abstained']} of {an['n']}",
        f"gold retrieved    {gr['n']} questions: cited a gold section in {gr['cited_gold']} "
        f"({gr['cited_gold_rate']:.0%}), abstained on {gr['abstained']}",
        f"gold missed       {gm['n']} questions: {gm['confident_answers']} answered confidently anyway "
        f"(grounded but wrong), {gm['abstained']} abstained",
        f"citations         {ci['answers_without_citation']} of {ci['answers']} answers cite nothing, "
        f"{ci['answers_with_invalid_citation']} cite a passage that was never sent",
    ]
    r = summary.get("retry") or {}
    if r.get("rounds") or r.get("gave_up"):
        lines.append(f"retry             {r['questions_retried']} questions needed a rewrite ({r['rounds']} rounds); "
                     f"{r['retried_and_found_gold']} of {r['retried_answerable']} answerable ones then had a gold section; "
                     f"grader still said no on {r['gave_up']} ({r['gave_up_on_not_covered']} not covered, "
                     f"{r['gave_up_on_answerable']} answerable)")
    v = summary.get("verification") or {}
    if v.get("answers_checked") or v.get("format_errors"):
        lines += [f"quotes            {v['fully_verified']} of {v['answers_checked']} answers fully verified; "
                  f"{v['with_fabricated_quote']} contain a quote not found in its passage "
                  f"({v['near_misses']} near misses); {v['format_errors']} unreadable replies",
                  f"                  claims: {v['claims_verified']} of {v['claims']} backed by a quote found in their passage",
                  f"                  of the answers that cited a gold section: {v['cited_gold_and_verified']} verified, "
                  f"{v['cited_gold_not_verified']} not"]
    return "\n".join(lines)


def run(questions: list[Question], retriever, chat: Chat, on_answer=None, tracer=NULL_TRACER,
        tags: dict | None = None, skipped: list[str] | None = None) -> list[AnswerScore]:
    """Answer every question through the traced pipeline, so each one leaves a trace tagged with its question id.

    A question whose model call times out is skipped (its id goes into `skipped`) so one stall cannot lose a long run."""
    scores = []
    for n, q in enumerate(questions, start=1):
        try:
            answer = answer_question(q.question, retriever, chat, tracer,
                                     tags={"source": "answer_eval", "question_id": q.id, "question_type": q.type,
                                           **(tags or {})})
        except ModelTimeout as exc:
            if skipped is not None:
                skipped.append(q.id)
            print(f"{n:>3}/{len(questions)} {q.id} [{q.type}] SKIPPED: {exc}", flush=True)
            continue
        scores.append(score_answer(q, answer))
        if on_answer:
            on_answer(n, len(questions), q, answer, scores[-1])
    return scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", help="a name from eval/setups.json (default: the file's default)")
    ap.add_argument("--ids", help="comma-separated question ids to run (default: all)")
    ap.add_argument("--save", action="store_true", help="write the numbers to eval/results/answers-<setup>.json")
    ap.add_argument("--no-trace", action="store_true", help="do not record a trace per question")
    args = ap.parse_args(argv)

    setup = None
    try:
        setup = get_setup(args.setup)
        questions = load_questions(DEFAULT_QUESTIONS)
        if args.ids:
            wanted = set(args.ids.split(","))
            questions = [q for q in questions if q.id in wanted]
            if not questions:
                print(f"no questions match {args.ids!r}")
                return 1
        retriever = build_retriever(setup, open_db(), make_embed(setup))
    except (LookupError, RuntimeError, ValueError) as exc:
        print(exc)
        return 1

    answers_path = ANSWERS_DIR / f"answers-{setup.name}.jsonl"
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    log = answers_path.open("w", encoding="utf-8")

    def on_answer(n, total, q, answer, score):
        flag = "ABSTAIN" if score.abstained else f"cites {score.cited}"
        retry = f"  rewrites={score.rounds}{' GRADER-NO' if score.gave_up else ''}" if score.rounds else ""
        print(f"{n:>3}/{total} {q.id} [{q.type}] {flag}  retrieved_gold={score.retrieved_gold} cited_gold={score.cited_gold}{retry}",
              flush=True)
        log.write(json.dumps({"id": q.id, "question": q.question, "answer": answer.text,
                              "claims": [{"claim": c.text, "passage": c.passage, "quote": c.quote} for c in answer.claims],
                              "sources": [h.chunk.chunk_id for h in answer.hits]}, ensure_ascii=False) + "\n")

    print(f"setup {setup.name}: {setup.retriever}, {setup.strategy}/{setup.variant}, k={setup.k}, llm {setup.llm}")
    try:
        skipped: list[str] = []
        scores = run(questions, retriever, make_chat(setup), on_answer,
                     tracer=NULL_TRACER if args.no_trace else Tracer(DEFAULT_TRACES), tags={"llm": setup.llm},
                     skipped=skipped)
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running, and was `ollama pull {setup.llm}` done?")
        return 1
    finally:
        log.close()

    summary = summarize(scores)
    summary["skipped_after_timeout"] = skipped
    print("\n" + report(summary))
    print(cache_report(default_cache().counts() if setup.use_cache else {}))
    if skipped:
        print(f"\nSKIPPED {len(skipped)} question(s) after a model timeout: {', '.join(skipped)}  "
              f"(rerun them with --ids {','.join(skipped)})")
    print(f"\nanswers written to {answers_path.name} (kept out of Git)")
    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"answers-{setup.name}.json"
        path.write_text(json.dumps({"setup": setup.to_dict(), "summary": summary,
                                    "per_question": [s.__dict__ for s in scores]}, indent=1), encoding="utf-8")
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
