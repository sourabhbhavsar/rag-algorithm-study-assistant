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
from functools import partial
from pathlib import Path

from rag.embed import ollama_embed
from rag.evalset import DEFAULT_QUESTIONS, Question, load_questions
from rag.evaluate import sections_of
from rag.generate import Answer, Chat, OllamaChat
from rag.pipeline import answer_question
from rag.retrieval import build_retriever
from rag.setups import get_setup
from rag.store import open_db
from rag.tracing import DEFAULT_TRACES, NULL_TRACER, Tracer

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


def score_answer(question: Question, answer: Answer) -> AnswerScore:
    gold = set(question.gold)
    retrieved_gold = any(sections_of(h.chunk) & gold for h in answer.hits)
    cited_gold = any(sections_of(hit.chunk) & gold for _, hit in answer.sources())
    return AnswerScore(question.id, question.type, question.covered, answer.abstained, len(answer.cited),
                       len(answer.invalid_citations), retrieved_gold, cited_gold)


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
    }


def report(summary: dict) -> str:
    nc, an, gr, gm, ci = (summary[k] for k in ("not_covered", "answerable", "gold_retrieved", "gold_missed", "citations"))
    return "\n".join([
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
    ])


def run(questions: list[Question], retriever, chat: Chat, on_answer=None, tracer=NULL_TRACER,
        tags: dict | None = None) -> list[AnswerScore]:
    """Answer every question through the traced pipeline, so each one leaves a trace tagged with its question id."""
    scores = []
    for n, q in enumerate(questions, start=1):
        answer = answer_question(q.question, retriever, chat, tracer,
                                 tags={"source": "answer_eval", "question_id": q.id, "question_type": q.type,
                                       **(tags or {})})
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
        retriever = build_retriever(setup, open_db(), partial(ollama_embed, model=setup.embedding_model))
    except (LookupError, RuntimeError, ValueError) as exc:
        print(exc)
        return 1

    answers_path = ANSWERS_DIR / f"answers-{setup.name}.jsonl"
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    log = answers_path.open("w", encoding="utf-8")

    def on_answer(n, total, q, answer, score):
        flag = "ABSTAIN" if score.abstained else f"cites {score.cited}"
        print(f"{n:>3}/{total} {q.id} [{q.type}] {flag}  retrieved_gold={score.retrieved_gold} cited_gold={score.cited_gold}",
              flush=True)
        log.write(json.dumps({"id": q.id, "question": q.question, "answer": answer.text,
                              "sources": [h.chunk.chunk_id for h in answer.hits]}, ensure_ascii=False) + "\n")

    print(f"setup {setup.name}: {setup.retriever}, {setup.strategy}/{setup.variant}, k={setup.k}, llm {setup.llm}")
    try:
        scores = run(questions, retriever, OllamaChat(model=setup.llm), on_answer,
                     tracer=NULL_TRACER if args.no_trace else Tracer(DEFAULT_TRACES), tags={"llm": setup.llm})
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running, and was `ollama pull {setup.llm}` done?")
        return 1
    finally:
        log.close()

    summary = summarize(scores)
    print("\n" + report(summary))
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
