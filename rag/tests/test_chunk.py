from rag.chunk import (Block, BookText, blocks_of, count_words, exercise_units, fixed_chunks, footnote_line_indexes,
                       is_diagram_line, pack, recursive_chunks, recursive_spans, render_block, split_oversized,
                       structure_chunks, summary, units_of)
from rag.structure import Line, Outline, Section


def L(text, pdf=1, printed=1):
    return Line(text, pdf, printed)


def lines_of(*texts, pdf=1):
    return [L(t, pdf, pdf) for t in texts]


def kinds(blocks):
    return [b.kind for b in blocks]


# ---------- blocks ----------

def test_a_blank_line_ends_a_paragraph():
    blocks = blocks_of(lines_of("First paragraph.", "", "Second paragraph."))
    assert [render_block(b) for b in blocks] == ["First paragraph.", "Second paragraph."]


def test_an_indented_line_after_a_sentence_end_starts_a_new_paragraph():
    # Paragraphs in this book are marked by a first-line indent, not by blank lines.
    blocks = blocks_of(lines_of("It ends here.", "    A new paragraph begins", "and continues."))
    assert [render_block(b) for b in blocks] == ["It ends here.", "A new paragraph begins and continues."]


def test_a_wrapped_line_stays_in_its_paragraph():
    blocks = blocks_of(lines_of("This sentence is wrapped", "across two lines."))
    assert [render_block(b) for b in blocks] == ["This sentence is wrapped across two lines."]


def test_deeply_indented_lines_are_code_and_keep_their_nesting():
    blocks = blocks_of(lines_of("Intro text:", "            Hanoi(n):", "                if n > 0", "                    move"))
    assert kinds(blocks) == ["text", "code"]
    assert render_block(blocks[1]) == "Hanoi(n):\n    if n > 0\n        move"


def test_a_figure_caption_is_its_own_block():
    assert kinds(blocks_of(lines_of("Some text.", "           Figure 1.4. A recursive algorithm"))) == ["text", "caption"]


def test_diagram_lines_with_wide_gaps_are_recognized():
    assert is_diagram_line("n/4    n/4    n/4    n/4    n/4")
    assert not is_diagram_line("x  ←  A[i]    〈〈comment〉〉")


def test_the_first_line_heading_is_its_own_block():
    blocks = blocks_of(lines_of("1.3      Tower of Hanoi", "The puzzle was published in 1883."))
    assert kinds(blocks) == ["heading", "text"] and render_block(blocks[0]) == "1.3 Tower of Hanoi"


def test_centered_single_word_labels_are_dropped_unless_asked_to_keep_them():
    text = lines_of("A real sentence.", "", "                    recursion", "", "More prose follows.")
    assert [render_block(b) for b in blocks_of(text)] == ["A real sentence.", "More prose follows."]
    assert len(blocks_of(text, keep_short_text=True)) == 3


def test_a_hyphenated_name_wrapped_across_lines_is_rejoined_without_a_space():
    block = Block("text", lines_of("the Floyd-", "Warshall algorithm"))
    assert render_block(block) == "the Floyd-Warshall algorithm"


# ---------- footnotes ----------

def page_with_footnote():
    return [L("The sentence begins on this page and the", 1, 1), L("", 1, 1), L("2 A footnote about the sentence.", 1, 1),
            L("continues on the next page. A new idea.", 2, 2)]


def test_footnote_lines_at_the_bottom_of_a_page_are_detected():
    marked = footnote_line_indexes(page_with_footnote())
    assert 2 in marked and 0 not in marked and 3 not in marked


def test_a_footnote_is_placed_after_the_paragraph_it_interrupted():
    blocks = blocks_of(page_with_footnote())
    assert [render_block(b) for b in blocks] == [
        "The sentence begins on this page and the continues on the next page. A new idea.",
        "2 A footnote about the sentence."]
    assert kinds(blocks) == ["text", "footnote"]


def test_a_footnote_followed_by_a_new_paragraph_is_simply_emitted_before_it():
    page = [L("Complete sentence.", 1, 1), L("", 1, 1), L("2 A footnote.", 1, 1), L("Next page paragraph.", 2, 2)]
    assert kinds(blocks_of(page)) == ["text", "footnote", "text"]


def test_numbered_exercise_lines_are_not_mistaken_for_footnotes():
    page = lines_of("Intro line.", "More text.", "1. Prove that it works.", "2. Show the converse.")
    assert footnote_line_indexes(page) == set()


# ---------- units ----------

def test_code_is_glued_to_the_paragraph_before_it_and_a_caption_to_the_code():
    blocks = [Block("text", lines_of("Intro.")), Block("code", lines_of("            x")), Block("caption", lines_of("Figure 1.1. x"))]
    assert [len(u) for u in units_of(blocks)] == [3]


def test_a_heading_is_glued_to_the_block_after_it():
    blocks = [Block("heading", lines_of("1.1 A")), Block("text", lines_of("Body.")), Block("text", lines_of("More."))]
    assert [len(u) for u in units_of(blocks)] == [2, 1]


def test_a_paragraph_ending_with_a_colon_is_glued_to_what_follows():
    blocks = [Block("text", lines_of("Consider the following:")), Block("text", lines_of("• one"))]
    assert [len(u) for u in units_of(blocks)] == [2]


def test_diagram_debris_is_dropped_but_its_caption_is_kept():
    blocks = [Block("text", lines_of("Text.")), Block("figure", lines_of("a    b    c    d")), Block("caption", lines_of("Figure 2.1. t"))]
    assert [b.kind for u in units_of(blocks) for b in u] == ["text", "caption"]


def test_each_numbered_exercise_with_its_parts_is_one_unit():
    blocks = blocks_of(lines_of("1. Prove it.", "(a) first part", "(b) second part", "2. Show that.", "(a) again"),
                       keep_short_text=True)
    assert [len(u) for u in exercise_units(blocks)] == [3, 2]


# ---------- packing ----------

def text_unit(words, tag="w"):
    return [Block("text", [L(" ".join(f"{tag}{i}" for i in range(words)) + ".")])]


def test_chunks_respect_the_word_limit():
    chunks = pack([text_unit(100, f"p{i}") for i in range(10)], max_words=250, min_words=50, overlap_words=0)
    assert all(sum(b.words for b in c) <= 250 for c in chunks) and len(chunks) == 5


def test_a_short_trailing_chunk_is_merged_into_the_previous_one():
    chunks = pack([text_unit(120), text_unit(120), text_unit(20)], max_words=250, min_words=60, overlap_words=0)
    assert len(chunks) == 1 or sum(b.words for b in chunks[-1]) >= 60


def test_overlap_repeats_a_short_closing_paragraph_at_the_start_of_the_next_chunk():
    units = [text_unit(100, "a"), text_unit(40, "b"), text_unit(100, "c"), text_unit(100, "d")]
    chunks = pack(units, max_words=150, min_words=50, overlap_words=50)
    first_words = chunks[0][-1].lines[0].text
    assert chunks[1][0].lines[0].text == first_words


def test_code_is_never_split_when_it_fits_and_stays_with_its_introduction():
    code = [Block("text", lines_of("The algorithm is:")), Block("code", lines_of(*["            step %d" % i for i in range(30)]))]
    chunks = pack([text_unit(300, "x"), code], max_words=350, min_words=50, overlap_words=0)
    holder = next(c for c in chunks if any(b.kind == "code" for b in c))
    assert any(b.kind == "text" and "algorithm is" in render_block(b) for b in holder)


def test_an_oversized_paragraph_is_split_at_sentence_boundaries():
    sentences = " ".join(f"Sentence number {i} is here and has several words in it." for i in range(60))
    pieces = split_oversized([Block("text", [L(sentences)])], max_words=100)
    assert len(pieces) > 1
    assert all(render_block(p[0]).endswith(".") for p in pieces)
    assert all(count_words(render_block(p[0])) <= 100 for p in pieces)


# ---------- strategies on a small outline ----------

def tiny_outline():
    body_a = [f"Paragraph {i} of section A. " + "alpha " * 60 for i in range(6)]
    body_b = [f"Paragraph {i} of section B. " + "beta " * 60 for i in range(6)]
    lines = []
    for n, text in enumerate(["1.1   Section A"] + sum([[p, ""] for p in body_a], []) + ["1.2   Section B"] +
                             sum([[p, ""] for p in body_b], [])):
        lines.append(L(text, pdf=2 + n // 8, printed=1 + n // 8))
    split = 1 + 12
    sections = [Section("1.1", "Section A", "section", 1, "Intro", 0, split),
                Section("1.2", "Section B", "section", 1, "Intro", split, len(lines))]
    return Outline(lines=lines, sections=sections)


def test_structure_chunks_never_cross_a_section_boundary_and_carry_metadata():
    chunks = structure_chunks(tiny_outline(), max_words=150, min_words=50, overlap_words=0)
    assert all(len(c.touches) == 1 for c in chunks)
    assert {c.section_id for c in chunks} == {"1.1", "1.2"}
    assert all("beta" not in c.text for c in chunks if c.section_id == "1.1")
    first = chunks[0]
    assert first.chunk_id == "1.1-001" and first.breadcrumb == "Intro > 1.1 Section A"
    assert first.citation.startswith("Chapter 1, Section 1.1, p")
    assert first.printed_start is not None and first.printed_start <= first.printed_end


def test_structure_chunks_are_deterministic():
    assert [c.text for c in structure_chunks(tiny_outline())] == [c.text for c in structure_chunks(tiny_outline())]


def test_fixed_chunks_slide_by_size_minus_overlap_and_can_cross_sections():
    chunks = fixed_chunks(tiny_outline(), size=200, overlap=50)
    assert all(c.words <= 200 for c in chunks)
    assert any(len(c.touches) > 1 for c in chunks)
    assert chunks[0].text.split()[-50:] == chunks[1].text.split()[:50]


def test_recursive_spans_prefer_paragraph_breaks_and_fit_the_limit():
    text = "one two three\n\nfour five six\n\n" + "seven " * 30
    spans = recursive_spans(text, max_words=10)
    assert all(count_words(text[a:b]) <= 10 for a, b in spans)
    assert text[spans[0][0]:spans[0][1]] == "one two three"


def test_recursive_chunks_stay_under_the_size_limit():
    assert all(c.words <= 200 for c in recursive_chunks(tiny_outline(), size=200, overlap=40))


def test_booktext_maps_offsets_back_to_lines_and_sections():
    book = BookText(tiny_outline())
    offset = book.text.index("beta")
    assert book.section_of_line(book.line_at(offset)).id == "1.2"


def test_summary_counts_cross_section_chunks():
    stats = summary(fixed_chunks(tiny_outline(), size=200, overlap=50), max_words=200)
    assert stats["cross_section"] >= 1 and stats["chunks"] >= 2


def test_matrix_rows_are_diagram_debris():
    from rag.chunk import is_diagram_line
    assert is_diagram_line("d   0 0 1 0 0 0 1 0 0 0 0 0 0")
    assert not is_diagram_line("The array has 0 or 1 in each of the 8 slots, so lookups take constant time.")
