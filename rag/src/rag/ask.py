"""Ask the book a question and read the answer: retrieve, answer from the passages, show the citations.

Usage:
    python -m rag.ask "how does edit distance work"
    python -m rag.ask "how does a hash table handle collisions"        # should say NOT COVERED
    python -m rag.ask "how does edit distance work" --closed-book      # no book, model memory only
    python -m rag.ask "..." --show-prompt                              # print exactly what the model is sent
"""
from __future__ import annotations

import argparse
import sys
from functools import partial

from rag.chunk import STRATEGIES
from rag.embed import DEFAULT_MODEL, ollama_embed
from rag.generate import DEFAULT_LLM, OllamaChat, grounded_messages
from rag.pipeline import answer_question, answer_without_book
from rag.search import snippet
from rag.store import DEFAULT_DB, load_chunks, open_db
from rag.tracing import DEFAULT_TRACES, NULL_TRACER, Tracer
from rag.vectors import VARIANTS, EmbedConfig, VectorIndex


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Answer a question from the book, with citations.")
    ap.add_argument("question")
    ap.add_argument("--closed-book", action="store_true", help="no retrieval: the model answers from memory")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="structure")
    ap.add_argument("--variant", choices=list(VARIANTS), default="plain")
    ap.add_argument("--with-exercises", action="store_true", help="also search the Exercises chunks")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--no-trace", action="store_true", help="do not record this request")
    ap.add_argument("--traces", default=str(DEFAULT_TRACES), help="where traces are appended")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--model", default=DEFAULT_MODEL, help="embedding model")
    ap.add_argument("--llm", default=DEFAULT_LLM, help="generating model")
    args = ap.parse_args(argv)

    chat = OllamaChat(model=args.llm)
    tracer = NULL_TRACER if args.no_trace else Tracer(args.traces)
    try:
        if args.closed_book:
            answer = answer_without_book(args.question, chat, tracer, tags={"source": "ask"})
        else:
            con = open_db(args.db)
            config = EmbedConfig(**{**VARIANTS[args.variant].__dict__, "model": args.model})
            index = VectorIndex.load(con, load_chunks(con, args.strategy), config)
            answer = answer_question(args.question, index, partial(ollama_embed, model=args.model), chat, tracer,
                                     k=args.k, kinds=None if args.with_exercises else {"section", "intro"},
                                     tags={"source": "ask", "strategy": args.strategy})
            if args.show_prompt:
                for m in grounded_messages(args.question, answer.hits):
                    print(f"--- {m['role']} ---\n{m['content']}\n")
    except LookupError as exc:
        print(exc)
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running, and was `ollama pull {args.llm}` done?")
        return 1

    print(f"[{answer.mode}] {args.question}\n\n{answer.text}\n")
    if answer.mode == "grounded":
        if answer.abstained:
            print("The model said the passages do not cover this question.")
        for n, hit in answer.sources():
            print(f"  [{n}] {hit.chunk.citation}  ({hit.chunk.chunk_id}, score {hit.score:.3f})\n      {snippet(hit.chunk.text, 150)}")
        if answer.invalid_citations:
            print(f"\n  WARNING: cited passage number(s) {answer.invalid_citations} were never in the prompt")
        if not answer.cited and not answer.abstained:
            print("\n  WARNING: the answer cites nothing")
    if tracer.last_trace_id:
        print(f"\ntrace {tracer.last_trace_id}   (python -m rag.traces --id {tracer.last_trace_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
