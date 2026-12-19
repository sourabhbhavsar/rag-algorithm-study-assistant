"""Probe the book: how many pages and chapters, and how clean is the text we can pull out of it?

This is NOT the real extraction (that is R1). It answers one question first: how much cleaning will R1 need?
PDFs store where to draw glyphs, not sentences, so extracted text can have broken math, jumbled pseudo-code,
and page headers/footers repeated in the middle of the content. Better to see that now than discover it
through bad retrieval scores later.

Usage:
    python -m rag.probe data/raw/algorithms.pdf            # summary + a sample page
    python -m rag.probe data/raw/algorithms.pdf --page 120 # show one page's extracted text
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

# Characters that usually mean "the extractor could not map this glyph to real text".
REPLACEMENT_CHAR = "\ufffd"
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
# Some extractors cannot map a font's glyph to a character and print the glyph's internal NAME instead,
# e.g. '/one.oldstyle./five.oldstyle' where the page says '15', or '/R.c2sc/E.c2sc' for a small-caps 'RE'.
# Only names with a font-variant suffix count (oldstyle digits, small caps, alternates). A looser pattern also
# matched URLs like '/creativecommons.org', which are real text, not damage.
GLYPH_NAME = re.compile(r"/[A-Za-z]+(?:\.(?:oldstyle|c2sc|sc[A-Za-z]*|Alt|\d+))+")
# Typographic ligatures (fi, fl, ff, ...) arrive as ONE special character, so 'first' becomes 'ﬁrst' and no longer
# matches a search for 'first'. Both extractors can do this; it must be undone before indexing.
LIGATURES = re.compile("[\ufb00-\ufb06]")
# Symbols that show up in math and pseudo-code. Not errors, but good to know how many pages depend on them.
MATH_SYMBOLS = re.compile(r"[\u2200-\u22ff\u2190-\u21ff\u03b1-\u03c9\u0391-\u03a9\u2264\u2265\u221a\u2211\u220f\u221e]")


def chapters(reader: PdfReader) -> list[tuple[str, int]]:
    """Top-level bookmarks as (title, page number starting at 1). Empty if the PDF has no outline."""
    found: list[tuple[str, int]] = []
    for item in reader.outline:
        if isinstance(item, list):      # nested lists are sub-sections of the previous entry: skip, top level only
            continue
        try:
            found.append((str(item.title), reader.get_destination_page_number(item) + 1))
        except Exception:               # a broken bookmark should not stop the probe
            continue
    return found


def normalize_line(line: str) -> str:
    """Turn '  Page 123  ' and '  Page 124  ' into the same string, so repeated headers/footers can be counted."""
    return re.sub(r"\d+", "#", line.strip().lower())


def repeated_edges(pages: list[str], share: float = 0.3, edge_lines: int = 2) -> list[tuple[str, int]]:
    """Lines that appear in the first/last lines of many pages: almost certainly running headers or page numbers.

    If we left them in, every chunk would carry 'Algorithms  Jeff Erickson  #' and pollute search results.
    """
    counts: Counter[str] = Counter()
    for text in pages:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        edge = lines[:edge_lines] + lines[-edge_lines:]
        for norm in {normalize_line(ln) for ln in edge}:
            counts[norm] += 1
    cutoff = max(3, int(len(pages) * share))
    return [(line, n) for line, n in counts.most_common() if n >= cutoff and line not in ("", "#")]


def quality_report(pages: list[str]) -> dict:
    """Numbers that describe how clean the extracted text is."""
    n = len(pages)
    garbled = [i + 1 for i, t in enumerate(pages) if REPLACEMENT_CHAR in t or PRIVATE_USE.search(t)]
    nearly_empty = [i + 1 for i, t in enumerate(pages) if len(t.strip()) < 200]
    math_pages = [i + 1 for i, t in enumerate(pages) if MATH_SYMBOLS.search(t)]
    chars = sum(len(t) for t in pages)
    return {
        "pages": n,
        "characters": chars,
        "avg_chars_per_page": round(chars / n) if n else 0,
        "pages_with_garbled_glyphs": garbled,
        "pages_with_glyph_names": sum(1 for t in pages if GLYPH_NAME.search(t)),
        "pages_with_ligatures": sum(1 for t in pages if LIGATURES.search(t)),
        "pages_nearly_empty": nearly_empty,
        "pages_with_math_symbols": len(math_pages),
        "repeated_header_footer_lines": repeated_edges(pages),
    }


def probe(path: str | Path) -> dict:
    """Open the PDF and gather everything the summary prints. Returns data, prints nothing (so tests can check it)."""
    reader = PdfReader(str(path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return {"path": str(path), "chapters": chapters(reader), "report": quality_report(pages), "pages_text": pages}


def _short(numbers: list[int], limit: int = 12) -> str:
    shown = ", ".join(str(x) for x in numbers[:limit])
    return shown + (f", ... (+{len(numbers) - limit} more)" if len(numbers) > limit else "") if numbers else "none"


def print_summary(result: dict, sample_page: int | None) -> None:
    rep = result["report"]
    print(f"File: {result['path']}")
    print(f"Pages: {rep['pages']}   characters: {rep['characters']:,}   average per page: {rep['avg_chars_per_page']:,}")
    print(f"Chapters (top-level bookmarks): {len(result['chapters'])}")
    for title, page in result["chapters"][:40]:
        print(f"    p.{page:>4}  {title}")
    print("\nExtraction quality")
    print(f"  pages with garbled glyphs : {_short(rep['pages_with_garbled_glyphs'])}")
    print(f"  pages with glyph names    : {rep['pages_with_glyph_names']} of {rep['pages']}   (e.g. '/one.oldstyle' instead of '1')")
    print(f"  pages with ligatures      : {rep['pages_with_ligatures']} of {rep['pages']}   (e.g. 'ﬁrst' instead of 'first')")
    print(f"  pages nearly empty        : {_short(rep['pages_nearly_empty'])}")
    print(f"  pages using math symbols  : {rep['pages_with_math_symbols']} of {rep['pages']}")
    print("  repeated header/footer lines (these must be removed in R1):")
    if rep["repeated_header_footer_lines"]:
        for line, n in rep["repeated_header_footer_lines"][:8]:
            print(f"      {n:>4} pages: {line!r}")
    else:
        print("      none found")
    page = sample_page or min(rep["pages"], 40)
    if 1 <= page <= rep["pages"]:
        print(f"\n--- extracted text of page {page} ---")
        print(result["pages_text"][page - 1][:1800])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Show how clean the book's extracted text is.")
    ap.add_argument("pdf", nargs="?", default=None, help="path to the PDF (default: the file in data/SOURCE.json)")
    ap.add_argument("--page", type=int, help="print this page's extracted text (1-based)")
    args = ap.parse_args(argv)

    path = args.pdf
    if path is None:
        from rag.corpus import load_manifest
        path = load_manifest()["file"]
    print_summary(probe(path), args.page)
    return 0


if __name__ == "__main__":
    sys.exit(main())
