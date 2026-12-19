"""Ask the index a question and read what comes back: the quickest way to FEEL how retrieval behaves.

Usage:
    python -m rag.search "how does edit distance work"
    python -m rag.search "why does Dijkstra fail with negative edges" --k 8
    python -m rag.search "memoization" --variant prefix --strategy recursive
    python -m rag.search "edit distance" --no-exercises          # skip the Exercises chunks
"""
from __future__ import annotations

import argparse
import sys
from functools import partial

from rag.chunk import STRATEGIES
from rag.embed import DEFAULT_MODEL, ollama_embed
from rag.store import DEFAULT_DB, load_chunks, open_db
from rag.vectors import VARIANTS, EmbedConfig, VectorIndex


def snippet(text: str, width: int = 260) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[:width].rsplit(" ", 1)[0] + " ..."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Search the book by meaning.")
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="structure")
    ap.add_argument("--variant", choices=list(VARIANTS), default="plain")
    ap.add_argument("--no-exercises", action="store_true")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args(argv)

    con = open_db(args.db)
    chunks = load_chunks(con, args.strategy)
    config = EmbedConfig(**{**VARIANTS[args.variant].__dict__, "model": args.model})
    try:
        index = VectorIndex.load(con, chunks, config)
        hits = index.ask(args.question, partial(ollama_embed, model=args.model), k=args.k,
                         kinds={"section", "intro"} if args.no_exercises else None)
    except LookupError as exc:
        print(exc)
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}\nIs Ollama running?")
        return 1
    print(f"{args.strategy}/{args.variant}, top {len(hits)} for: {args.question!r}\n")
    for hit in hits:
        c = hit.chunk
        print(f"{hit.rank}. {hit.score:.3f}  {c.citation}  [{c.chunk_id}, {c.kind}]\n   {c.breadcrumb}\n   {snippet(c.text)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
