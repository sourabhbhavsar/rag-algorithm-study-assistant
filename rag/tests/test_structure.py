from rag.clean import CleanPage
from rag.structure import (BODY_HEADING, TOC_SECTION, build_outline, chapters_from_bookmarks, parse_toc, title_key)


def page(pdf, printed, text):
    return CleanPage(pdf_page=pdf, printed_page=printed, header=None, text=text)


# A tiny book: page 1 is the table of contents, chapters start on pages 2 and 5, the index on page 8.
TOC = (
    "Table of Contents\n"
    "0 Introduction                                  1\n"
    "  0.1 What is an algorithm? . . . . . . . . . .   1\n"
    "1 Recursion                                     4\n"
    "  1.1 Reductions . . . . . . . . . . . . . . . .   4\n"
    "  1.2 Mergesort . . . . . . . . . . . . . . . . .   5\n"
    "  \u00aa1.3 Hard Part . . . . . . . . . . . . . . . . .   6\n"
    "  Exercises . . . . . . . . . . . . . . . . .   7\n"
)


def tiny_book(overrides=None):
    overrides = overrides or {}
    pages = [
        page(1, None, TOC),
        page(2, 1, "An epigraph about algorithms.\n\n0.1   What is an algorithm?\nAn algorithm is a recipe."),
        page(3, 2, "More about recipes."),
        page(4, 3, "A closing paragraph."),
        page(5, 4, "Recursion epigraph.\n\n1.1   Reductions\nReduce one problem to another."),
        page(6, 5, "Text before.\n1.2   Mergesort\nSplit, sort, merge."),
        page(7, 6, "\u00aa1.3   Hard Part\nAdvanced material."),
        page(8, 7, "Exercises\n1. Prove it."),
        page(9, 8, "Index of terms\nalgorithm 1"),
    ]
    pages = [overrides.get(p.pdf_page, p) for p in pages]
    bookmarks = [("Table of Contents", 1), ("Introduction", 2), ("Recursion", 5), ("Index", 9)]
    return pages, bookmarks


def test_bookmarks_become_numbered_chapters_and_mark_the_back_matter():
    chapters, back = chapters_from_bookmarks([("Preface", 1), ("Introduction", 2), ("Recursion", 5), ("Index", 9),
                                              ("Colophon", 10)])
    assert chapters == [(0, "Introduction", 2), (1, "Recursion", 5)] and back == 9


def test_toc_lines_give_section_number_title_and_printed_page():
    assert TOC_SECTION.match("  1.2 Mergesort . . . . . . . . 26").groups() == ("1.2", "Mergesort", "26")
    assert TOC_SECTION.match("1 Recursion      21") is None            # chapter lines are not sections


def test_parse_toc_reads_only_pages_before_the_first_chapter():
    pages, _ = tiny_book()
    toc = parse_toc(pages, first_chapter_page=2)
    assert toc["0.1"] == ("What is an algorithm?", 1) and toc["1.2"] == ("Mergesort", 5)
    assert "1.1" in toc and len(toc) == 4 and toc["1.3"] == ("Hard Part", 6)    # 'ª1.3' marker before the number


def test_body_heading_accepts_one_or_many_spaces():
    assert BODY_HEADING.match("3.3 Interpunctio Verborum Redux").group(1) == "3.3"
    assert BODY_HEADING.match("  1.4        Mergesort").group(2) == "Mergesort"
    assert BODY_HEADING.match("\u00aa1.8   Linear-Time Selection").group(1) == "1.8"
    assert BODY_HEADING.match("Figure 3.3. Interpunctio verborum velox") is None


def test_title_key_ignores_marker_case_and_punctuation():
    assert title_key("\u00aaFormal Definitions (HC SVNT") == title_key("formal definitions - hc svnt dr")


def test_outline_finds_chapter_intros_sections_and_exercises():
    outline = build_outline(*tiny_book())
    ids = [(s.id, s.kind) for s in outline.sections]
    assert ids == [("0", "intro"), ("0.1", "section"), ("1", "intro"), ("1.1", "section"), ("1.2", "section"),
                   ("1.3", "section"), ("1.x", "exercises")]
    assert outline.problems == []


def test_a_section_can_start_in_the_middle_of_a_page():
    outline = build_outline(*tiny_book())
    sec = next(s for s in outline.sections if s.id == "1.2")
    assert outline.lines[sec.start].text.startswith("1.2")          # the 'Text before.' line stays in section 1.1
    previous = next(s for s in outline.sections if s.id == "1.1")
    assert "Text before." in [ln.text for ln in outline.section_lines(previous)]


def test_chapter_epigraph_belongs_to_the_chapter_intro():
    outline = build_outline(*tiny_book())
    intro = next(s for s in outline.sections if s.id == "1")
    assert [ln.text for ln in outline.section_lines(intro)][0] == "Recursion epigraph."


def test_sections_do_not_overlap_and_cover_all_content():
    outline = build_outline(*tiny_book())
    assert outline.sections[0].start == 0 and outline.sections[-1].end == len(outline.lines)
    for a, b in zip(outline.sections, outline.sections[1:]):
        assert a.end == b.start


def test_front_matter_and_index_are_excluded():
    outline = build_outline(*tiny_book())
    texts = " ".join(ln.text for ln in outline.lines)
    assert "Table of Contents" not in texts and "Index of terms" not in texts


def test_advanced_marker_is_recorded_and_removed_from_the_title():
    outline = build_outline(*tiny_book())
    sec = next(s for s in outline.sections if s.id == "1.3")
    assert sec.advanced is True and sec.title == "Hard Part"
    assert next(s for s in outline.sections if s.id == "1.1").advanced is False


def test_pages_of_reports_printed_pages_not_pdf_pages():
    outline = build_outline(*tiny_book())
    sec = next(s for s in outline.sections if s.id == "0.1")
    assert outline.pages_of(sec) == (1, 3)           # pdf pages 2 to 4


def test_a_missing_heading_is_reported_not_guessed():
    pages, bookmarks = tiny_book({6: page(6, 5, "Text before.\nNo heading here.\nSplit, sort, merge.")})
    outline = build_outline(pages, bookmarks)
    assert any("1.2" in p and "heading not found" in p for p in outline.problems)
    assert "1.2" not in [s.id for s in outline.sections]


def test_a_heading_with_the_wrong_title_is_not_accepted():
    pages, bookmarks = tiny_book({6: page(6, 5, "Text before.\n1.2   Something Else Entirely\nbody")})
    assert any("1.2" in p for p in build_outline(pages, bookmarks).problems)


def test_a_heading_one_page_off_the_toc_is_tolerated():
    # The TOC says printed page 5 for 1.2, but the heading is on the next page.
    pages, bookmarks = tiny_book({6: page(6, 5, "Text only."), 7: page(7, 6, "1.2   Mergesort\n\u00aa1.3   Hard Part\nx")})
    outline = build_outline(pages, bookmarks)
    assert "1.2" in [s.id for s in outline.sections]


def test_garbled_title_is_fixed():
    from rag.structure import fix_title
    assert fix_title("Mātrāvr.tta") == "Mātrāvṛtta"
    assert fix_title("Mergesort") == "Mergesort"
