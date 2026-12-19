import shutil

import pytest

from rag.compare import HYPHEN_BREAK, run, score, squash
from rag.extract import EXTRACTORS, pypdf_pages, poppler_pages, poppler_layout_pages

needs_poppler = pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler not installed")


def test_every_extractor_is_registered_by_name():
    assert set(EXTRACTORS) == {"pypdf", "poppler", "poppler-layout", "pymupdf"}


def test_pypdf_returns_one_string_per_page(tiny_pdf):
    pages = pypdf_pages(tiny_pdf)
    assert len(pages) == 6 and "heap supports insert" in pages[0]


@needs_poppler
def test_poppler_returns_one_string_per_page_without_a_phantom_last_page(tiny_pdf):
    # pdftotext ends its output with a form feed; a naive split would add an empty 7th page.
    assert len(poppler_pages(tiny_pdf)) == 6
    assert len(poppler_layout_pages(tiny_pdf)) == 6


@needs_poppler
def test_poppler_and_pypdf_agree_on_clean_text(tiny_pdf):
    for a, b in zip(pypdf_pages(tiny_pdf), poppler_pages(tiny_pdf)):
        assert squash(a).split() and "logarithmic" in squash(b)


def test_squash_collapses_layout_whitespace():
    assert squash("a   b\n\n  c\td") == "a b c d"


def test_score_counts_needles_and_reports_the_misses():
    pages = ["Tower of Hanoi", "the \ufb01rst page", "clean"]
    result = score(pages, needles=[(1, "Tower of Hanoi"), (2, "first page"), (9, "nowhere")])
    assert result["needles_found"] == 1                      # 'first' with a ligature does not match 'first'
    assert (2, "first page") in result["needle_misses"]
    assert (9, "nowhere") in result["needle_misses"]         # a page number out of range is a miss, not a crash


def test_score_counts_damage():
    pages = ["Figure /one.oldstyle./five.oldstyle", "\ufb01nd", "bad \ufffd char", "recur-\nsion"]
    result = score(pages, needles=[])
    assert (result["glyph_name_pages"], result["ligature_pages"], result["replacement_pages"]) == (1, 1, 1)
    assert result["hyphen_breaks"] == 1


def test_hyphen_break_pattern_ignores_real_hyphens():
    assert HYPHEN_BREAK.search("recur-\nsion") and not HYPHEN_BREAK.search("divide-and-conquer")


def test_run_reports_a_failing_extractor_instead_of_crashing(tiny_pdf, monkeypatch):
    def broken(_path):
        raise RuntimeError("not installed")

    monkeypatch.setitem(EXTRACTORS, "pymupdf", broken)
    results = run(tiny_pdf, ["pypdf", "pymupdf"])
    assert "error" in results["pymupdf"] and results["pypdf"]["pages"] == 6
