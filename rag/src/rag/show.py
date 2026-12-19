"""Read what is in the chunk store: the quickest way to check that retrieval will be searching sensible text.

Usage:
    python -m rag.show                         # counts and sizes per strategy and kind
    python -m rag.show --id 3.7-002            # one chunk, in full, with its metadata
    python -m rag.show --section 3.7           # every chunk of one section
    python -m rag.show --random 5              # five random chunks (fixed seed, so you see the same ones each time)
    python -m rag.show --grep "edit distance"  # chunks containing a phrase (case-insensitive)
    python -m rag.show --strategy recursive    # look at another strategy
"""
from __future__ import annotations

import argparse
import random
import sys

from rag.chunk import Chunk
from rag.store import DEFAULT_DB, load_chunks, open_db


def describe(chunk: Chunk) -> str:
    return (f"--- {chunk.strategy}/{chunk.chunk_id} | {chunk.citation} | {chunk.words} words | {chunk.kind}"
            f"{' | advanced' if chunk.advanced else ''} | touches {chunk.touches}\n"
            f"    {chunk.breadcrumb}\n{chunk.text}\n")


def select(chunks: list[Chunk], *, chunk_id: str | None = None, section: str | None = None, grep: str | None = None,
           sample: int = 0, seed: int = 0) -> list[Chunk]:
    if chunk_id:
        return [c for c in chunks if c.chunk_id == chunk_id]
    if section:
        return [c for c in chunks if c.section_id == section]
    if grep:
        needle = grep.lower()
        return [c for c in chunks if needle in c.text.lower()]
    if sample:
        return random.Random(seed).sample(chunks, min(sample, len(chunks)))
    return []


def stats_table(chunks: list[Chunk]) -> str:
    rows = ["kind        chunks   words"]
    for kind in ("intro", "section", "exercises"):
        part = [c for c in chunks if c.kind == kind]
        if part:
            rows.append(f"{kind:<10} {len(part):>7} {sum(c.words for c in part):>7}")
    rows.append(f"{'total':<10} {len(chunks):>7} {sum(c.words for c in chunks):>7}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect the chunk store.")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--strategy", default="structure")
    ap.add_argument("--id")
    ap.add_argument("--section")
    ap.add_argument("--grep")
    ap.add_argument("--random", type=int, default=0, dest="sample")
    args = ap.parse_args(argv)

    chunks = load_chunks(open_db(args.db), args.strategy)
    if not chunks:
        print(f"No chunks stored for strategy {args.strategy!r}. Run: python -m rag.ingest --strategy {args.strategy}")
        return 1
    chosen = select(chunks, chunk_id=args.id, section=args.section, grep=args.grep, sample=args.sample)
    if not (args.id or args.section or args.grep or args.sample):
        print(f"strategy: {args.strategy}\n{stats_table(chunks)}")
        return 0
    if not chosen:
        print("No chunk matches.")
        return 1
    print(f"{len(chosen)} chunk(s)\n")
    for chunk in chosen[:20]:
        print(describe(chunk))
    if len(chosen) > 20:
        print(f"... and {len(chosen) - 20} more (narrow the query to see them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
