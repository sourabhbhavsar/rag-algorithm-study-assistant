"""Compare the extractors on the real book, with numbers, so the choice is not a matter of taste.

Two kinds of evidence:
  1. Whole-book damage counts: pages with glyph-name junk, ligatures, replacement characters, and words
     broken by a hyphen at a line end.
  2. Needles: short strings we KNOW appear on specific pages (checked by eye in the PDF). If an extractor
     garbles them, it will fail to find them. This catches problems the damage counters cannot see.

Usage:
    python -m rag.compare                      # score every extractor on data/raw book from data/SOURCE.json
    python -m rag.compare --show 44 62         # also print the first lines of those pages for each extractor
    python -m rag.compare --only poppler pymupdf
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from rag.extract import EXTRACTORS
from rag.probe import GLYPH_NAME, LIGATURES, REPLACEMENT_CHAR

# (page number starting at 1, text that must appear on that page). Whitespace is collapsed before comparing,
# because line breaks and spacing are layout, not content. Chosen to cover prose, pseudo-code, math,
# accented names, figure captions, numbers, headings, and a ligature word.
NEEDLES: list[tuple[int, str]] = [
    (44, "Tower of Hanoi"),
    (44, "18,446,744,073,709,551,615"),
    (44, "move disk n from src to dst"),
    (44, "1.4 Mergesort"),
    (60, "formal field of study"),          # contains the 'fi' ligature
    (60, "Figure 1.15"),
    (60, "Schönhage-Strassen"),             # accented letter
    (60, "published an algorithm that runs in O(n log n) time"),
    (62, "PeasantPower"),
    (62, "Piṅgala"),                        # dotted letter
    (120, "dynamic programming"),
    (120, "Futuristic Can-Do Zeitgeist"),
    (125, "3.5 Warning: Greed is Stupid"),
    (250, "6.3 Topological Sort"),
    (250, "topological ordering"),
]

HYPHEN_BREAK = re.compile(r"[a-z]-\n[a-z]")     # 'recur-\nsion': a word split across lines


def squash(text: str) -> str:
    """Collapse all runs of whitespace to one space, so layout does not decide whether a needle matches."""
    return re.sub(r"\s+", " ", text)


def score(pages: list[str], needles: list[tuple[int, str]] = NEEDLES) -> dict:
    """Damage counts plus needle hit rate for one extractor's output."""
    found = 0
    misses = []
    for page_no, needle in needles:
        text = squash(pages[page_no - 1]) if 1 <= page_no <= len(pages) else ""
        if needle in text:
            found += 1
        else:
            misses.append((page_no, needle))
    return {
        "pages": len(pages),
        "characters": sum(len(p) for p in pages),
        "glyph_name_pages": sum(1 for p in pages if GLYPH_NAME.search(p)),
        "ligature_pages": sum(1 for p in pages if LIGATURES.search(p)),
        "replacement_pages": sum(1 for p in pages if REPLACEMENT_CHAR in p),
        "hyphen_breaks": sum(len(HYPHEN_BREAK.findall(p)) for p in pages),
        "needles_found": found,
        "needles_total": len(needles),
        "needle_misses": misses,
    }


def run(path: str | Path, names: list[str]) -> dict[str, dict]:
    """Run each extractor, time it, and score it. An extractor that cannot run reports why instead of crashing."""
    results: dict[str, dict] = {}
    for name in names:
        started = time.time()
        try:
            pages = EXTRACTORS[name](path)
        except Exception as exc:
            results[name] = {"error": str(exc)}
            continue
        result = score(pages)
        result["seconds"] = round(time.time() - started, 1)
        result["pages_text"] = pages
        results[name] = result
    return results


def print_table(results: dict[str, dict]) -> None:
    cols = ["pages", "glyph_name_pages", "ligature_pages", "replacement_pages", "hyphen_breaks", "needles", "seconds"]
    print(f"{'extractor':<16}" + "".join(f"{c:>19}" for c in cols))
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<16}  could not run: {r['error']}")
            continue
        needles = f"{r['needles_found']}/{r['needles_total']}"
        row = [r["pages"], r["glyph_name_pages"], r["ligature_pages"], r["replacement_pages"], r["hyphen_breaks"],
               needles, r["seconds"]]
        print(f"{name:<16}" + "".join(f"{str(v):>19}" for v in row))
    print("\nNeedles that were missed:")
    for name, r in results.items():
        if "error" not in r and r["needle_misses"]:
            for page_no, needle in r["needle_misses"]:
                print(f"  {name:<16} p.{page_no}: {needle!r}")


def show_pages(results: dict[str, dict], pages: list[int], lines: int = 18) -> None:
    for page_no in pages:
        for name, r in results.items():
            if "error" in r:
                continue
            print(f"\n=== {name}, page {page_no} (first {lines} non-empty lines) ===")
            shown = [ln for ln in r["pages_text"][page_no - 1].splitlines() if ln.strip()][:lines]
            print("\n".join(shown))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score the PDF extractors on the book.")
    ap.add_argument("pdf", nargs="?", help="PDF path (default: the file in data/SOURCE.json)")
    ap.add_argument("--only", nargs="*", choices=list(EXTRACTORS), help="run just these extractors")
    ap.add_argument("--show", nargs="*", type=int, default=[], help="print these pages' text for each extractor")
    args = ap.parse_args(argv)

    path = args.pdf
    if path is None:
        from rag.corpus import load_manifest
        path = load_manifest()["file"]
    results = run(path, args.only or list(EXTRACTORS))
    print_table(results)
    show_pages(results, args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
