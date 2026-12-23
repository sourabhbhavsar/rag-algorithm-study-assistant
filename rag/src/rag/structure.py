"""Recover the book's structure: which chapter and section every line of text belongs to.

Chunks must never cross a section boundary and every chunk needs a citation like "Chapter 3, Section 3.2, p.107".
Neither comes for free from the PDF, so we rebuild them from three sources that cross-check each other:

  1. BOOKMARKS      give the chapters (exact titles and PDF pages).
  2. TABLE OF CONTENTS  lists every section with its number, title and printed page. It is the ground truth for
                    WHICH sections exist and roughly where they start.
  3. BODY HEADINGS  ('1.4    Mergesort', numbers followed by several spaces) tell us the exact LINE where each
                    section starts, because sections usually start in the middle of a page.

Any section we cannot locate is reported in `Outline.problems` instead of being guessed silently.

Usage:
    python -m rag.structure              # print the outline and the validation report
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

from rag.clean import CleanPage

# Bookmarks that are not chapters. Everything between 'Introduction' and these is a numbered chapter (0, 1, 2, ...).
NON_CHAPTER_BOOKMARKS = {"preface", "table of contents", "index", "index of people", "index of pseudocode",
                         "image credits", "colophon"}

# '1.4    Mergesort' or 'ª1.8   Linear-Time Selection': number, spaces, title. The 'ª' marks an advanced section.
# Spacing varies ('3.3 Interpunctio...' has one space), so the pattern is loose and the match is validated instead:
# the number AND the title must agree with the table-of-contents entry we are looking for.
BODY_HEADING = re.compile(r"^\s*\u00aa?(\d+\.\d+)\s+(\S.*)$")
# A table-of-contents line: '1.4 Mergesort . . . . . . . . 26'  (number, title, dot leader, printed page)
TOC_SECTION = re.compile(r"^\s*\u00aa?(\d+\.\d+)\s+(.+?)\s*(?:\. ?){3,}\s*(\d+)\s*$")
EXERCISES_HEADING = re.compile(r"^\s*Exercises\s*$")


@dataclass
class Line:
    text: str
    pdf_page: int
    printed_page: int | None


@dataclass
class Section:
    id: str                 # '1.4', '1.x' for exercises, '1' for the chapter introduction
    title: str
    kind: str               # 'intro' | 'section' | 'exercises'
    chapter: int
    chapter_title: str
    start: int              # index of the first line in the flat list of lines
    end: int = 0            # one past the last line (filled in after all starts are known)
    advanced: bool = False  # the book marks harder, optional sections with a leading 'ª'


@dataclass
class Outline:
    lines: list[Line]
    sections: list[Section]
    problems: list[str] = field(default_factory=list)

    def section_lines(self, section: Section) -> list[Line]:
        return self.lines[section.start:section.end]

    def pages_of(self, section: Section) -> tuple[int | None, int | None]:
        """First and last PRINTED page the section touches (what a reader looks up in the book)."""
        printed = [ln.printed_page for ln in self.section_lines(section) if ln.printed_page is not None]
        return (printed[0], printed[-1]) if printed else (None, None)


def flatten(pages: list[CleanPage]) -> list[Line]:
    """All pages as one list of lines, each remembering the page it came from."""
    return [Line(text, p.pdf_page, p.printed_page) for p in pages for text in p.text.splitlines()]


def chapters_from_bookmarks(bookmarks: list[tuple[str, int]]) -> tuple[list[tuple[int, str, int]], int | None]:
    """(number, title, first PDF page) for each chapter, and the PDF page where the back matter (index) starts."""
    chapters: list[tuple[int, str, int]] = []
    back_matter = None
    for title, page in bookmarks:
        if title.strip().lower() in NON_CHAPTER_BOOKMARKS:
            if title.strip().lower() == "index" and back_matter is None:
                back_matter = page
            continue
        chapters.append((len(chapters), title.strip(), page))
    return chapters, back_matter


ADVANCED_MARK = "\u00aa"

# Titles whose accents the PDF extracts as stray periods ('Mātrāvr.tta'); the correct spelling is set by hand.
TITLE_FIXES = {"Mātrāvr.tta": "Mātrāvṛtta"}


def fix_title(title: str) -> str:
    return TITLE_FIXES.get(title, title)


def title_key(title: str) -> str:
    """Compare titles loosely: drop the advanced marker, case and punctuation, and use only the first 15 characters
    (a long title can wrap onto a second line in the body)."""
    return re.sub(r"[^a-z0-9]", "", title.lower())[:15]


def parse_toc(pages: list[CleanPage], first_chapter_page: int) -> dict[str, tuple[str, int]]:
    """{'1.4': ('Mergesort', 26)} from the table-of-contents pages (everything before the first chapter)."""
    toc: dict[str, tuple[str, int]] = {}
    for page in pages:
        if page.pdf_page >= first_chapter_page:
            break
        for ln in page.text.splitlines():
            m = TOC_SECTION.match(ln)
            if m and m.group(1) not in toc:
                toc[m.group(1)] = (m.group(2).strip(), int(m.group(3)))
    return toc


def build_outline(pages: list[CleanPage], bookmarks: list[tuple[str, int]]) -> Outline:
    chapters, back_matter = chapters_from_bookmarks(bookmarks)
    if not chapters:
        raise ValueError("no chapter bookmarks found: cannot build an outline")
    first_page = chapters[0][2]
    last_page = (back_matter - 1) if back_matter else len(pages)

    # Only the chapters' own pages become searchable content; front matter and the index are left out.
    content_pages = [p for p in pages if first_page <= p.pdf_page <= last_page]
    lines = flatten(content_pages)
    toc = parse_toc(pages, first_page)
    problems: list[str] = []

    # Where do chapters start? At the first line of their bookmark page.
    page_start: dict[int, int] = {}
    for idx, ln in enumerate(lines):
        page_start.setdefault(ln.pdf_page, idx)
    chapter_of_page: dict[int, tuple[int, str]] = {}
    for n, (num, title, start_page) in enumerate(chapters):
        end_page = chapters[n + 1][2] - 1 if n + 1 < len(chapters) else last_page
        for pg in range(start_page, end_page + 1):
            chapter_of_page[pg] = (num, title)
    printed_to_pdf = {ln.printed_page: ln.pdf_page for ln in lines if ln.printed_page is not None}

    sections: list[Section] = []

    for num, title, start_page in chapters:
        if start_page in page_start:
            sections.append(Section(str(num), title, "intro", num, title, page_start[start_page]))
        else:
            problems.append(f"chapter {num} ({title}): start page {start_page} has no text")

    # Numbered sections: look for the heading line on the page the table of contents points to (or its neighbours).
    for sec_id, (title, printed) in toc.items():
        chapter_no = int(sec_id.split(".")[0])
        pdf_page = printed_to_pdf.get(printed)
        chapter = next((c for c in chapters if c[0] == chapter_no), None)
        if pdf_page is None or chapter is None:
            problems.append(f"{sec_id} {title!r}: printed page {printed} not found in the book")
            continue
        found = None
        for page in (pdf_page, pdf_page + 1, pdf_page - 1):          # tolerate a heading one page off the TOC
            for idx in range(page_start.get(page, 0), page_start.get(page + 1, len(lines))):
                m = BODY_HEADING.match(lines[idx].text)
                if m and m.group(1) == sec_id and title_key(m.group(2)) == title_key(title):
                    found = idx
                    break
            if found is not None:
                break
        if found is None:
            problems.append(f"{sec_id} {title!r}: heading not found near printed page {printed}")
            continue
        advanced = title.startswith(ADVANCED_MARK) or lines[found].text.lstrip().startswith(ADVANCED_MARK)
        sections.append(Section(sec_id, fix_title(title.lstrip(ADVANCED_MARK)), "section", chapter_no, chapter[1], found,
                                advanced=advanced))

    # 'Exercises' appears once per chapter, as a heading line of its own after the numbered sections.
    for num, title, start_page in chapters:
        pages_range = [pg for pg, (n, _) in chapter_of_page.items() if n == num]
        lo, hi = min(pages_range), max(pages_range)
        for idx in range(page_start.get(lo, 0), page_start.get(hi + 1, len(lines))):
            if EXERCISES_HEADING.match(lines[idx].text):
                sections.append(Section(f"{num}.x", "Exercises", "exercises", num, title, idx))
                break

    sections.sort(key=lambda s: (s.start, s.kind != "intro"))
    for i, sec in enumerate(sections):
        sec.end = sections[i + 1].start if i + 1 < len(sections) else len(lines)
        if sec.end <= sec.start:
            problems.append(f"{sec.id}: empty or out-of-order section (start {sec.start}, end {sec.end})")
    return Outline(lines=lines, sections=sections, problems=problems)


def main() -> int:
    from pypdf import PdfReader

    from rag.clean import clean_book
    from rag.corpus import load_manifest
    from rag.extract import poppler_layout_pages
    from rag.probe import chapters as bookmarks_of

    path = load_manifest()["file"]
    cleaned, _ = clean_book(poppler_layout_pages(path))
    outline = build_outline(cleaned, bookmarks_of(PdfReader(path)))

    kinds = {k: sum(1 for s in outline.sections if s.kind == k) for k in ("intro", "section", "exercises")}
    print(f"{len(outline.lines)} lines, {len(outline.sections)} sections: {kinds}")
    current = None
    for sec in outline.sections:
        if sec.chapter != current:
            current = sec.chapter
            print(f"\nChapter {sec.chapter}: {sec.chapter_title}")
        first, last = outline.pages_of(sec)
        size = sum(len(ln.text.split()) for ln in outline.section_lines(sec))
        print(f"  {sec.id:<6} {sec.title[:44]:<46} pp.{first}-{last}  {size:>6} words")
    print(f"\nProblems ({len(outline.problems)}):")
    for problem in outline.problems:
        print("  " + problem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
