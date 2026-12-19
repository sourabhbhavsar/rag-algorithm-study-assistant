"""Clean the extracted text so that what we index is what a reader would read.

Input: one string per page from the chosen extractor (poppler with -layout).
Output: a CleanPage per page with the running header and printed page number split off the body,
ligatures and accents repaired, line-end hyphenation fixed, and the page's left margin removed.

The rules were written after looking at the real book (see README, R1):
  * Even pages start with a chapter header   '1. RECURSION'
  * Odd pages start with a section header    '3.5. Warning: Greed is Stupid'  (note the period after the number;
    a REAL heading in the body has no period: '3.5    Warning: Greed is Stupid'), sometimes with a leading 'ª'
    marking an advanced section, or just 'Exercises'.
  * The last line of a page is its printed page number, which differs from the PDF page number
    (front matter shifts it by 18), so we keep both: readers look pages up by the printed number.
  * Chapter-opening pages have no header, just an epigraph, so a header is only removed when it matches a pattern.

Usage:
    python -m rag.clean --show 44 125        # before/after for those PDF pages, plus totals
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Typographic ligatures are single characters ('ﬁ'); search needs the plain letters ('fi').
# We use an explicit map plus NFC composition instead of NFKC, because NFKC also rewrites characters we must keep
# (it turns the 'ª' advanced-section marker into 'a' and flattens superscripts).
LIGATURE_MAP = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
                "\ufb05": "st", "\ufb06": "st"}

CHAPTER_HEADER = re.compile(r"^\s*\d+\. [A-Z][A-Z ,&'\-]+\s*$")           # '1. RECURSION'
# 'ª' counts as a LETTER to regex's \w, so it must be named explicitly next to any other stray symbol.
SECTION_HEADER = re.compile(r"^\s*[\u00aa\W]?\d+\.\d+\. \S.*$")            # '3.5. Warning...' / 'ª1.8. Linear-Time...'
EXERCISES_HEADER = re.compile(r"^\s*Exercises\s*$")
PAGE_NUMBER = re.compile(r"^\s*(\d{1,4})\s*$")

HYPHEN_AT_END = re.compile(r"([A-Za-z]+)-$")
STARTS_LOWER = re.compile(r"^([a-z]+)")


@dataclass
class CleanPage:
    pdf_page: int              # 1-based position in the PDF file
    printed_page: int | None   # the number printed on the page (None for front matter and unnumbered pages)
    header: str | None         # the running header that was removed, kept for reference
    text: str                  # the cleaned body


def normalize_unicode(text: str) -> str:
    """Replace ligatures with plain letters and compose accents ('n' + combining dot becomes one 'ṅ')."""
    for ligature, plain in LIGATURE_MAP.items():
        text = text.replace(ligature, plain)
    return unicodedata.normalize("NFC", text)


def split_header_and_number(page: str) -> tuple[str | None, str, int | None]:
    """Separate a page into (running header, body, printed page number). Either part can be missing."""
    lines = page.splitlines()
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if not non_empty:
        return None, "", None

    header = None
    first = non_empty[0]
    if CHAPTER_HEADER.match(lines[first]) or SECTION_HEADER.match(lines[first]) or EXERCISES_HEADER.match(lines[first]):
        header = lines[first].strip()
        lines[first] = ""

    printed = None
    last = non_empty[-1]
    if last != first or header is None:      # do not treat a header line as the page number
        m = PAGE_NUMBER.match(lines[last])
        if m:
            printed = int(m.group(1))
            lines[last] = ""
    return header, "\n".join(lines), printed


def dedent(body: str) -> str:
    """Remove the page's left margin but keep relative indentation (pseudo-code nesting depends on it)."""
    lines = [ln.rstrip() for ln in body.splitlines()]
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()]
    margin = min(indents) if indents else 0
    lines = [ln[margin:] if ln.strip() else "" for ln in lines]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")      # at most one blank line in a row


LINE_END_SPLIT = re.compile(r"[A-Za-z]+-\n[ \t]*[a-z]+")


def build_vocab(texts: list[str]) -> Counter:
    """Words (3+ letters, lower case) as they appear in running text across the whole book.

    Pieces on either side of a line-end hyphen are left out, so a fragment like 'manu' (from 'manu-factured')
    is NOT counted as a word. Otherwise every fragment would vouch for itself.
    """
    vocab: Counter = Counter()
    for text in texts:
        vocab.update(re.findall(r"[a-z]{3,}", LINE_END_SPLIT.sub(" ", text).lower()))
    return vocab


def dehyphenate(body: str, vocab: Counter) -> tuple[str, int, int]:
    """Repair words split across lines ('recur-' / 'sion').

    A hyphen at the end of a line can mean either a split word ('recur-sion') or a real compound ('stored-program').
    We join the pieces when either signal says "one word":
      1. the joined word occurs elsewhere in the book as an ordinary word ('recursion'), or
      2. the left piece is not a word anywhere in the book ('manu' in 'manu-factured'; 4+ letters, so that
         short prefixes like 're' or 'kd' are not guessed at).
    Otherwise we keep the hyphen. (Raw poppler output glues blindly and turns 'stored-program' into 'storedprogram'.)
    Returns (text, number joined, number kept with their hyphen).
    """
    lines = body.splitlines()
    out: list[str] = []
    joined = kept = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        left = HYPHEN_AT_END.search(line)
        nxt = lines[i + 1].lstrip() if i + 1 < len(lines) else ""
        right = STARTS_LOWER.match(nxt)
        if left and right:
            word = (left.group(1) + right.group(1)).lower()
            left_is_not_a_word = len(left.group(1)) >= 4 and vocab.get(left.group(1).lower(), 0) == 0
            if vocab.get(word, 0) >= 1 or left_is_not_a_word:
                out.append(line[:-1] + nxt)         # drop the hyphen: 'recur' + 'sion'
                joined += 1
            else:
                out.append(line + nxt)              # keep it: 'stored-' + 'program'
                kept += 1
            i += 2
        else:
            out.append(line)
            i += 1
    return "\n".join(out), joined, kept


def clean_book(pages: list[str]) -> tuple[list[CleanPage], dict]:
    """Clean every page. Two passes, because the hyphen rule needs a vocabulary built from the whole book."""
    stats = {"ligatures_replaced": 0, "headers_removed": 0, "page_numbers_found": 0, "hyphens_joined": 0,
             "hyphens_kept": 0}
    staged = []
    for page in pages:
        stats["ligatures_replaced"] += sum(page.count(lig) for lig in LIGATURE_MAP)
        header, body, printed = split_header_and_number(normalize_unicode(page))
        stats["headers_removed"] += header is not None
        stats["page_numbers_found"] += printed is not None
        staged.append((header, dedent(body), printed))

    vocab = build_vocab([body for _, body, _ in staged])
    result = []
    for number, (header, body, printed) in enumerate(staged, start=1):
        text, joined, kept = dehyphenate(body, vocab)
        stats["hyphens_joined"] += joined
        stats["hyphens_kept"] += kept
        result.append(CleanPage(pdf_page=number, printed_page=printed, header=header, text=text))
    return result, stats


def main(argv: list[str] | None = None) -> int:
    from rag.corpus import load_manifest
    from rag.extract import poppler_layout_pages

    ap = argparse.ArgumentParser(description="Clean the book's extracted text and show what changed.")
    ap.add_argument("--show", nargs="*", type=int, default=[], help="PDF pages to print before and after")
    args = ap.parse_args(argv)

    path = Path(load_manifest()["file"])
    raw = poppler_layout_pages(path)
    cleaned, stats = clean_book(raw)
    print(f"Cleaned {len(cleaned)} pages")
    for key, value in stats.items():
        print(f"  {key:<20} {value}")
    for page_no in args.show:
        page = cleaned[page_no - 1]
        print(f"\n=== PDF page {page_no} | printed page {page.printed_page} | header removed: {page.header!r} ===")
        print("--- before (first 14 non-empty lines) ---")
        print("\n".join([ln for ln in raw[page_no - 1].splitlines() if ln.strip()][:14]))
        print("--- after (first 14 non-empty lines) ---")
        print("\n".join([ln for ln in page.text.splitlines() if ln.strip()][:14]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
