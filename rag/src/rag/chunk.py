"""Chunking: cut the book into passages that retrieval can find and the model can cite.

Three strategies produce the same `Chunk` type, so R3 can compare them on the same questions:

  structure   (the real one) works one SECTION at a time, so a chunk never crosses a section boundary. Inside a
              section it finds blocks (paragraphs, pseudo-code, captions), keeps pseudo-code glued to the paragraph
              that introduces it, drops diagram debris, and packs blocks up to a word limit with a little overlap.
              Exercises are split at problem numbers.
  recursive   baseline. Our own version of the common recursive splitter: tries paragraph breaks first, then
              line breaks, then spaces, until pieces fit. Knows nothing about sections.
  fixed       baseline. A sliding window of N words. Knows nothing about anything.

Every chunk carries the metadata a citation needs (chapter, section, kind, printed pages).
For the two baselines, section fields describe where the chunk STARTS and `touches` lists every section it overlaps.

Usage:
    python -m rag.chunk                          # statistics for the structure strategy
    python -m rag.chunk --strategy recursive
    python -m rag.chunk --section 3.7            # print every chunk of one section
"""
from __future__ import annotations

import argparse
import bisect
import re
import statistics
import sys
from dataclasses import dataclass, field

from rag.structure import BODY_HEADING, Line, Outline, Section

MAX_WORDS = 350          # target upper size of a chunk, in words
MIN_WORDS = 120          # a chunk smaller than this is merged into its neighbour where possible
OVERLAP_WORDS = 50       # a trailing block this short is repeated at the start of the next chunk

# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class Chunk:
    chunk_id: str
    strategy: str
    chapter: int
    chapter_title: str
    section_id: str
    section_title: str
    kind: str                       # 'section' | 'intro' | 'exercises'
    advanced: bool
    printed_start: int | None
    printed_end: int | None
    text: str
    words: int
    touches: list[str] = field(default_factory=list)   # every section id this chunk overlaps

    @property
    def breadcrumb(self) -> str:
        """'Dynamic Programming > 3.7 Edit Distance': the trail used later as an embedding header (see README)."""
        return f"{self.chapter_title} > {self.section_id} {self.section_title}"

    @property
    def citation(self) -> str:
        pages = (f"p.{self.printed_start}" if self.printed_start == self.printed_end
                 else f"pp.{self.printed_start}-{self.printed_end}")
        return f"Chapter {self.chapter}, Section {self.section_id}, {pages}"


def count_words(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------------------------------------------
# Blocks: the pieces a section is made of
# ---------------------------------------------------------------------------------------------------------------

CAPTION = re.compile(r"^\s*(Figure|Table)\s+\d+\.\d+\.")
LIST_ITEM = re.compile(r"^\s*(\([a-z0-9]{1,3}\)|[\u2022\u2013\-]\s|\d{1,3}\.\s)")
EXERCISE_START = re.compile(r"^\s{0,3}(\d{1,3})\.\s+\S")
SENTENCE_END = re.compile(r"[.?!:)\u201d\"]\s*$")
CODE_INDENT = 12         # lines indented this far past the page margin are pseudo-code
GAP = re.compile(r"\S {4,}\S")


@dataclass
class Block:
    kind: str                # 'text' | 'code' | 'figure' | 'caption' | 'heading' | 'footnote'
    lines: list[Line]

    @property
    def words(self) -> int:
        return sum(count_words(ln.text) for ln in self.lines)


# A footnote starts with its number, either alone on a line ('   5') or followed by the text ('3 This translation...').
FOOTNOTE_START = re.compile(r"^\s{0,14}\d{1,2}(\s*$|\s+[A-Z\u201c\"(])")


def indent_of(text: str) -> int:
    return len(text) - len(text.lstrip(" "))


def is_diagram_line(text: str) -> bool:
    """Layout mode spreads diagram labels across the page: three or more wide gaps between tokens in one line."""
    if len(GAP.findall(text)) >= 3:
        return True
    # Rows of a drawn matrix ('d   0 0 1 0 0 0 1 0 ...'): mostly bare 0/1 tokens.
    tokens = text.split()
    return len(tokens) >= 8 and sum(t in ("0", "1") for t in tokens) / len(tokens) >= 0.7


def footnote_line_indexes(lines: list[Line]) -> set[int]:
    """Footnotes sit at the bottom of a page. From the first footnote-looking line in a page's lower half to the end
    of that page, every line is footnote text."""
    marked: set[int] = set()
    start = 0
    while start < len(lines):
        end = start
        while end < len(lines) and lines[end].pdf_page == lines[start].pdf_page:
            end += 1
        filled = [k for k in range(start, end) if lines[k].text.strip()]
        for pos in range(len(filled) // 2, len(filled)):
            if FOOTNOTE_START.match(lines[filled[pos]].text):
                marked.update(filled[pos:])
                break
        start = end
    return marked


def split_footnotes(lines: list[Line]) -> list[Block]:
    """One block per footnote, starting at each line that begins with a footnote number."""
    blocks: list[Block] = []
    for line in lines:
        if not blocks or FOOTNOTE_START.match(line.text):
            blocks.append(Block("footnote", []))
        blocks[-1].lines.append(line)
    return blocks


def blocks_of(lines: list[Line], keep_short_text: bool = False) -> list[Block]:
    """Group a section's lines into blocks. Over-splitting text is harmless (small blocks are packed together again);
    what must never happen is cutting INSIDE pseudo-code or separating it from its introduction.

    Footnotes are pulled out of the page flow and placed right after the paragraph they interrupted, so a sentence
    that continues on the next page stays in one piece. The section heading becomes its own block. Single words or
    two-word fragments left by diagrams are dropped (`keep_short_text=True` keeps them, for exercise lists).
    """
    footnotes = footnote_line_indexes(lines)
    blocks: list[Block] = []
    held: list[Line] = []            # footnote lines waiting for their paragraph to end
    current: Block | None = None

    def close():
        nonlocal current, held
        if current and current.lines:
            blocks.append(current)
        current = None
        if held:
            blocks.extend(split_footnotes(held))
            held = []

    previous_text = ""
    for i, line in enumerate(lines):
        text = line.text
        if i in footnotes:
            held.append(line)
            continue
        if not text.strip():
            close()
            previous_text = ""
            continue
        ind = indent_of(text)
        # The section heading is the first line of the section: keep it as a block of its own.
        if i == 0 and BODY_HEADING.match(text):
            close()
            blocks.append(Block("heading", [line]))
            previous_text = ""
            continue
        if CAPTION.match(text):
            close()
            blocks.append(Block("caption", [line]))
            previous_text = ""
            continue
        if is_diagram_line(text):
            kind = "figure"
        elif ind >= CODE_INDENT:
            kind = "code"
        else:
            kind = "text"
        starts_new = (
            current is None or current.kind != kind
            or (kind == "text" and (LIST_ITEM.match(text) or (ind >= 2 and SENTENCE_END.search(previous_text))))
        )
        # A page that ended with footnotes may end in the middle of a sentence; the next page then continues it.
        # The footnotes stay held until that paragraph closes, so they land AFTER the finished sentence.
        if held and current is None and kind == "text" and (text.lstrip()[:1].islower() or text.lstrip()[:1] in "\u201c\""):
            starts_new = False
            for j in range(len(blocks) - 1, -1, -1):
                if blocks[j].kind == "text":
                    current = blocks.pop(j)
                    break
                if blocks[j].kind != "footnote":
                    break
        if starts_new:
            close()
            current = Block(kind, [])
        current.lines.append(line)
        previous_text = text
    close()
    return [b for b in blocks if keep_short_text or not is_label_debris(b)]


def is_label_debris(block: Block) -> bool:
    """One to three plain words with no punctuation or digits is almost always a diagram label. Centered labels have a
    big indent, so they look like code to the indent rule; both kinds are checked."""
    if block.kind not in ("text", "code"):
        return False
    text = render_block(block)
    return (count_words(text) <= 3 and re.fullmatch(r"[A-Za-z ]+", text) is not None
            and not LIST_ITEM.match(block.lines[0].text))


def render_block(block: Block) -> str:
    """Text blocks are reflowed into one paragraph; code keeps its line breaks and relative indentation."""
    if block.kind == "code":
        margin = min(indent_of(ln.text) for ln in block.lines)
        return "\n".join(ln.text[margin:].rstrip() for ln in block.lines)
    if block.kind == "heading":
        return " ".join(block.lines[0].text.split())
    out = ""
    for ln in block.lines:
        piece = ln.text.strip()
        if not out:
            out = piece
        elif out.endswith("-") and piece[:1].isupper():
            out += piece                       # 'Floyd-' + 'Warshall': a hyphenated name wrapped across lines
        else:
            out += " " + piece
    return out


# ---------------------------------------------------------------------------------------------------------------
# Units: blocks that must stay together
# ---------------------------------------------------------------------------------------------------------------

def units_of(blocks: list[Block]) -> list[list[Block]]:
    """Glue pseudo-code to the text before it, a caption to the figure or code before it, and a text block that ends
    with ':' to whatever follows. Diagram debris is dropped here (its caption stays, since it describes the figure)."""
    units: list[list[Block]] = []
    for block in blocks:
        if block.kind == "figure":
            continue
        previous = units[-1] if units else None
        if previous and len(previous) == 1 and previous[0].kind == "heading":
            previous.append(block)                       # a heading never ends a chunk on its own
        elif previous and block.kind == "code" and previous[-1].kind in ("text", "code"):
            previous.append(block)
        elif previous and block.kind == "caption" and previous[-1].kind in ("code", "text"):
            previous.append(block)
        elif previous and previous[-1].kind == "text" and render_block(previous[-1]).endswith(":") and len(previous) == 1:
            previous.append(block)
        else:
            units.append([block])
    return units


def exercise_units(blocks: list[Block]) -> list[list[Block]]:
    """In an Exercises section, one numbered problem (with its parts (a), (b), ...) is one unit."""
    units: list[list[Block]] = []
    for block in blocks:
        if block.kind == "figure":
            continue
        starts = block.kind == "text" and EXERCISE_START.match(block.lines[0].text)
        if starts or not units:
            units.append([block])
        else:
            units[-1].append(block)
    return units


# ---------------------------------------------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------------------------------------------

def unit_words(unit: list[Block]) -> int:
    return sum(b.words for b in unit)


def split_oversized(unit: list[Block], max_words: int) -> list[list[Block]]:
    """A unit longer than the limit is split: first between its blocks, then inside a text block at sentence ends,
    and inside pseudo-code only as a last resort, at line breaks."""
    if len(unit) > 1:
        pieces: list[list[Block]] = []
        for block in unit:
            pieces.extend(split_oversized([block], max_words) if block.words > max_words else [[block]])
        return pieces
    block = unit[0]
    if block.words <= max_words:
        return [unit]
    if block.kind == "text":
        sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z\u201c\"(])", render_block(block))
        pieces, current = [], []
        for sentence in sentences:
            if current and count_words(" ".join(current + [sentence])) > max_words:
                pieces.append(current)
                current = []
            current.append(sentence)
        if current:
            pieces.append(current)
        line = block.lines[0]
        return [[Block("text", [Line(" ".join(p), line.pdf_page, line.printed_page)])] for p in pieces]
    parts, current = [], []                       # code or caption: split at line breaks
    for ln in block.lines:
        if current and sum(count_words(c.text) for c in current) + count_words(ln.text) > max_words:
            parts.append(current)
            current = []
        current.append(ln)
    if current:
        parts.append(current)
    return [[Block(block.kind, p)] for p in parts]


def pack(units: list[list[Block]], max_words: int = MAX_WORDS, min_words: int = MIN_WORDS,
         overlap_words: int = OVERLAP_WORDS) -> list[list[Block]]:
    """Greedily fill chunks with units up to `max_words`. Returns each chunk as a list of blocks."""
    flat: list[list[Block]] = []
    for unit in units:
        flat.extend(split_oversized(unit, max_words) if unit_words(unit) > max_words else [unit])

    chunks: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for unit in flat:
        w = unit_words(unit)
        if current and size + w > max_words and size >= min_words:
            chunks.append(current)
            tail = current[-1]
            current = [tail] if tail.kind == "text" and tail.words <= overlap_words else []
            size = sum(b.words for b in current)
        current = current + unit
        size += w
    if current:
        # A short final chunk is merged into the previous one if the result is not much over the limit.
        if chunks and size < min_words and sum(b.words for b in chunks[-1]) + size <= int(max_words * 1.3):
            chunks[-1] = chunks[-1] + [b for b in current if b not in chunks[-1]]
        else:
            chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------------------------------------------
# Strategy 1: structure-aware chunking
# ---------------------------------------------------------------------------------------------------------------

def chunk_text(blocks: list[Block]) -> str:
    return "\n\n".join(render_block(b) for b in blocks)


def pages_of_lines(lines: list[Line]) -> tuple[int | None, int | None]:
    printed = [ln.printed_page for ln in lines if ln.printed_page is not None]
    return (min(printed), max(printed)) if printed else (None, None)


def make_chunk(strategy: str, chunk_id: str, section: Section, lines: list[Line], text: str,
               touches: list[str]) -> Chunk:
    first, last = pages_of_lines(lines)
    return Chunk(chunk_id=chunk_id, strategy=strategy, chapter=section.chapter, chapter_title=section.chapter_title,
                 section_id=section.id, section_title=section.title, kind=section.kind, advanced=section.advanced,
                 printed_start=first, printed_end=last, text=text, words=count_words(text), touches=touches)


def structure_chunks(outline: Outline, max_words: int = MAX_WORDS, min_words: int = MIN_WORDS,
                     overlap_words: int = OVERLAP_WORDS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in outline.sections:
        blocks = blocks_of(outline.section_lines(section), keep_short_text=section.kind == "exercises")
        units = exercise_units(blocks) if section.kind == "exercises" else units_of(blocks)
        for i, packed in enumerate(pack(units, max_words, min_words, overlap_words), start=1):
            lines = [ln for b in packed for ln in b.lines]
            chunks.append(make_chunk("structure", f"{section.id}-{i:03d}", section, lines, chunk_text(packed),
                                     [section.id]))
    return chunks


# ---------------------------------------------------------------------------------------------------------------
# Baselines: no structure at all
# ---------------------------------------------------------------------------------------------------------------

class BookText:
    """The whole book as one string, with a way to map any character position back to its line and section."""

    def __init__(self, outline: Outline):
        self.outline = outline
        self.text = "\n".join(ln.text.strip() for ln in outline.lines)
        self.line_starts: list[int] = []
        pos = 0
        for ln in outline.lines:
            self.line_starts.append(pos)
            pos += len(ln.text.strip()) + 1
        self.section_starts = [s.start for s in outline.sections]

    def line_at(self, offset: int) -> int:
        return max(0, bisect.bisect_right(self.line_starts, offset) - 1)

    def section_of_line(self, line_index: int) -> Section:
        return self.outline.sections[max(0, bisect.bisect_right(self.section_starts, line_index) - 1)]

    def chunk(self, strategy: str, chunk_id: str, start: int, end: int) -> Chunk:
        first, last = self.line_at(start), self.line_at(max(start, end - 1))
        section = self.section_of_line(first)
        touched = []
        for i in range(first, last + 1):
            sid = self.section_of_line(i).id
            if sid not in touched:
                touched.append(sid)
        text = self.text[start:end].strip()
        return make_chunk(strategy, chunk_id, section, self.outline.lines[first:last + 1], text, touched)


def fixed_chunks(outline: Outline, size: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[Chunk]:
    """A sliding window of `size` words, moving forward by size - overlap. Cuts wherever the window ends."""
    book = BookText(outline)
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", book.text)]
    step = max(1, size - overlap)
    chunks = []
    for n, i in enumerate(range(0, len(words), step), start=1):
        window = words[i:i + size]
        chunks.append(book.chunk("fixed", f"fixed-{n:04d}", window[0][0], window[-1][1]))
        if i + size >= len(words):
            break
    return chunks


def recursive_spans(text: str, max_words: int, separators: tuple[str, ...] = ("\n\n", "\n", " "),
                    base: int = 0) -> list[tuple[int, int]]:
    """Split `text` into spans of at most `max_words`, preferring the first separator in the list and recursing with
    the next one into any piece that is still too long. Returns (start, end) offsets into the original string."""
    if count_words(text) <= max_words or not separators:
        return [(base, base + len(text))]
    sep, rest = separators[0], separators[1:]
    spans: list[tuple[int, int]] = []
    pos = 0
    for part in text.split(sep):
        if part.strip():
            if count_words(part) > max_words:
                spans.extend(recursive_spans(part, max_words, rest, base + pos))
            else:
                spans.append((base + pos, base + pos + len(part)))
        pos += len(part) + len(sep)
    return spans


def recursive_chunks(outline: Outline, size: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[Chunk]:
    """Our version of the common recursive splitter: split into small natural pieces, then merge neighbours into
    chunks up to `size` words, repeating the last pieces (up to `overlap` words) at the start of the next chunk."""
    book = BookText(outline)
    pieces = recursive_spans(book.text, max_words=max(1, size // 4))
    chunks, group, group_words = [], [], 0
    n = 0

    def flush():
        nonlocal group, group_words, n
        if group:
            n += 1
            chunks.append(book.chunk("recursive", f"recursive-{n:04d}", group[0][0], group[-1][1]))

    for span in pieces:
        w = count_words(book.text[span[0]:span[1]])
        if group and group_words + w > size:
            flush()
            keep, kept_words = [], 0
            for prev in reversed(group):
                pw = count_words(book.text[prev[0]:prev[1]])
                if kept_words + pw > overlap:
                    break
                keep.insert(0, prev)
                kept_words += pw
            group, group_words = keep, kept_words
        group.append(span)
        group_words += w
    flush()
    return chunks


STRATEGIES = {"structure": structure_chunks, "recursive": recursive_chunks, "fixed": fixed_chunks}


def summary(chunks: list[Chunk], max_words: int = MAX_WORDS) -> dict:
    sizes = [c.words for c in chunks]
    return {"chunks": len(chunks), "min": min(sizes), "median": int(statistics.median(sizes)), "max": max(sizes),
            "over_limit": sum(1 for s in sizes if s > max_words * 1.3),
            "under_min": sum(1 for s in sizes if s < MIN_WORDS),
            "cross_section": sum(1 for c in chunks if len(c.touches) > 1)}


def main(argv: list[str] | None = None) -> int:
    from pypdf import PdfReader

    from rag.clean import clean_book
    from rag.corpus import load_manifest
    from rag.extract import poppler_layout_pages
    from rag.probe import chapters as bookmarks_of
    from rag.structure import build_outline

    ap = argparse.ArgumentParser(description="Chunk the book and show statistics or samples.")
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="structure")
    ap.add_argument("--section", help="print every chunk whose section id matches, e.g. 3.7 or 1.x")
    ap.add_argument("--sample", type=int, default=0, help="print N evenly spaced chunks")
    args = ap.parse_args(argv)

    path = load_manifest()["file"]
    cleaned, _ = clean_book(poppler_layout_pages(path))
    outline = build_outline(cleaned, bookmarks_of(PdfReader(path)))
    chunks = STRATEGIES[args.strategy](outline)
    print(f"{args.strategy}: {summary(chunks)}")

    shown = [c for c in chunks if c.section_id == args.section] if args.section else \
        [chunks[i] for i in range(0, len(chunks), max(1, len(chunks) // args.sample))][:args.sample] if args.sample else []
    for c in shown:
        print(f"\n--- {c.chunk_id} | {c.citation} | {c.words} words | touches {c.touches} ---\n{c.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
