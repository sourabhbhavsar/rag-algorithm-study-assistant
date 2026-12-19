"""Ingestion: run the whole pipeline and bring the chunk store up to date.

    verify corpus -> extract (poppler) -> clean -> structure -> chunk -> sync into SQLite

Safe to re-run at any time: unchanged chunks are skipped, so a second run reports "added 0, updated 0, removed 0".

Usage:
    python -m rag.ingest                       # the structure strategy
    python -m rag.ingest --strategy all        # structure, recursive and fixed, for the R3 comparison
    python -m rag.ingest --db data/derived/chunks.sqlite
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rag.chunk import MAX_WORDS, MIN_WORDS, OVERLAP_WORDS, STRATEGIES, Chunk, summary
from rag.store import DEFAULT_DB, SyncResult, open_db, set_meta, sync_chunks


def build_chunks(strategy: str, pdf_path: str | Path | None = None) -> list[Chunk]:
    """Run extraction, cleaning and structure recovery, then chunk with the chosen strategy."""
    from pypdf import PdfReader

    from rag.clean import clean_book
    from rag.corpus import load_manifest
    from rag.extract import poppler_layout_pages
    from rag.probe import chapters as bookmarks_of
    from rag.structure import build_outline

    path = pdf_path or load_manifest()["file"]
    cleaned, _ = clean_book(poppler_layout_pages(path))
    outline = build_outline(cleaned, bookmarks_of(PdfReader(str(path))))
    if outline.problems:
        raise RuntimeError("structure problems, refusing to index a broken outline:\n  " + "\n  ".join(outline.problems))
    return STRATEGIES[strategy](outline)


def ingest(strategies: list[str], db_path: str | Path = DEFAULT_DB, pdf_path: str | Path | None = None) -> dict[str, SyncResult]:
    from rag.corpus import load_manifest, verify

    ok, message = verify()
    if not ok:
        raise RuntimeError(f"corpus check failed: {message}")
    manifest = load_manifest()
    con = open_db(db_path)
    results: dict[str, SyncResult] = {}
    for strategy in strategies:
        started = time.time()
        chunks = build_chunks(strategy, pdf_path)
        results[strategy] = sync_chunks(con, strategy, chunks)
        config = {"max_words": MAX_WORDS, "min_words": MIN_WORDS, "overlap_words": OVERLAP_WORDS,
                  "corpus_sha256": manifest["sha256"], "stats": summary(chunks)}
        set_meta(con, f"config:{strategy}", json.dumps(config))
        print(f"{strategy:<10} {len(chunks):>4} chunks  {results[strategy]}  ({time.time() - started:.1f}s)")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the chunks and sync them into the SQLite store.")
    ap.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="structure")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    args = ap.parse_args(argv)
    strategies = list(STRATEGIES) if args.strategy == "all" else [args.strategy]
    try:
        ingest(strategies, args.db)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print(f"Store: {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
