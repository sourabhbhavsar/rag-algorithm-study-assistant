"""Ask the book a question and read the answer: retrieve, answer from the passages, show the citations.

Usage:
    python -m rag.ask "how does edit distance work"
    python -m rag.ask "how does edit distance work" --setup vector      # a named setup from eval/setups.json
    python -m rag.ask "how does edit distance work" --closed-book       # no book: the model answers from memory
    python -m rag.ask "..." --show-prompt                               # print exactly what the model is sent

Everything about the pipeline (chunking, embeddings, reranker, how many passages, which model answers) comes from
the setup, so what you ask here is what `rag.evaluate` and `rag.answer_eval` measured.
"""
from __future__ import annotations

import argparse
import sys

from rag.cache import make_chat, make_embed
from rag.generate import grounded_messages
from rag.pipeline import answer_question, answer_without_book
from rag.retrieval import build_retriever
from rag.search import snippet
from rag.setups import get_setup
from rag.store import open_db
from rag.tracing import DEFAULT_TRACES, NULL_TRACER, Tracer
from rag.verify import verify_answer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Answer a question from the book, with citations.")
    ap.add_argument("question")
    ap.add_argument("--setup", help="a name from eval/setups.json (default: the file's default)")
    ap.add_argument("--closed-book", action="store_true", help="no retrieval: the model answers from memory")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--no-trace", action="store_true", help="do not record this request")
    args = ap.parse_args(argv)

    setup = None
    try:
        setup = get_setup(args.setup)
        chat = make_chat(setup)
        tracer = NULL_TRACER if args.no_trace else Tracer(DEFAULT_TRACES)
        if args.closed_book:
            answer = answer_without_book(args.question, chat, tracer, tags={"source": "ask", "setup": setup.name})
        else:
            retriever = build_retriever(setup, open_db(), make_embed(setup))
            answer = answer_question(args.question, retriever, chat, tracer, tags={"source": "ask"})
            if args.show_prompt:
                for m in grounded_messages(args.question, answer.hits, setup.answer_format, setup.passage_format):
                    print(f"--- {m['role']} ---\n{m['content']}\n")
    except (LookupError, RuntimeError, ValueError) as exc:
        print(exc)
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running, and was `ollama pull {setup.llm if setup else '<model>'}` done?")
        return 1

    print(f"[{answer.mode}, setup {setup.name}] {args.question}\n\n{answer.text}\n")
    if answer.mode == "grounded":
        if answer.retrieval_rounds:
            print(f"(the first search was judged not good enough: {answer.retrieval_rounds} rewrite round(s) were tried)\n")
        if answer.gave_up and answer.abstained:
            print("The passages were judged insufficient even after rewriting the question, so no answer was written.")
        elif answer.gave_up:
            print("(the grader was still not satisfied with the passages after rewriting, but the model was given them anyway)")
        if answer.abstained and not answer.gave_up:
            print("The model said the passages do not cover this question.")
        for n, hit in answer.sources():
            print(f"  [{n}] {hit.chunk.citation}  ({hit.chunk.chunk_id}, score {hit.score:.3f})\n      {snippet(hit.chunk.text, 150)}")
        if answer.invalid_citations:
            print(f"\n  WARNING: cited passage number(s) {answer.invalid_citations} were never in the prompt")
        if not answer.cited and not answer.abstained:
            print("\n  WARNING: the answer cites nothing")
        if answer.format == "evidence" and not answer.abstained:
            if answer.format_error:
                print(f"\n  WARNING: the reply could not be read: {answer.format_error}")
            else:
                check = verify_answer(answer)
                print(f"\nquote check: {'VERIFIED' if check.fully_verified else 'NOT VERIFIED'}: {check.reason}")
                for i, c in enumerate(check.claims, start=1):
                    hint = f" (closest match {c.near_miss:.0%})" if c.near_miss is not None else ""
                    print(f"  claim {i} [{c.passage}] {c.status}{hint}\n"
                          f"      claim: {snippet(c.claim, 110)}\n      quote: \"{snippet(c.quote, 110)}\"")
    if getattr(chat, "last_stats", {}).get("cache_hit"):
        print(f"\n(the model's reply came from the cache; it originally took {chat.last_stats.get('original_total_ms')} ms)")
    if tracer.last_trace_id:
        print(f"\ntrace {tracer.last_trace_id}   (python -m rag.traces --id {tracer.last_trace_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
