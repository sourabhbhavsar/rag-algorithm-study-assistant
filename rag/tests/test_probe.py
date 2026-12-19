from rag.probe import MATH_SYMBOLS, normalize_line, probe, quality_report, repeated_edges, main


def test_probe_counts_pages_and_finds_chapter_bookmarks(tiny_pdf):
    result = probe(tiny_pdf)
    assert result["report"]["pages"] == 6
    assert result["chapters"] == [("Chapter 1: Recursion", 1), ("Chapter 2: Sorting", 4)]


def test_probe_extracts_body_text(tiny_pdf):
    assert "heap supports insert" in probe(tiny_pdf)["pages_text"][2]


def test_running_header_is_detected_as_repeated(tiny_pdf):
    repeated = dict(probe(tiny_pdf)["report"]["repeated_header_footer_lines"])
    assert "algorithms - jeff erickson" in repeated


def test_page_numbers_do_not_hide_repeated_lines():
    # 'Page 3' and 'Page 4' differ as strings; after normalizing digits they are the same line.
    assert normalize_line("  Page 12 ") == normalize_line("page 99")


def test_repeated_edges_ignores_lines_that_are_not_repeated():
    # Each page's own lines differ in WORDS (digits are ignored when comparing), so only 'Header' repeats.
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    pages = [f"Header\nfirst {w}\nsecond {w[::-1]}\nthird {w}{w}" for w in words]
    lines = [line for line, _ in repeated_edges(pages)]
    assert "header" in lines
    assert not any("alpha" in line or "bravo" in line for line in lines)


def test_quality_report_flags_garbled_glyphs_and_empty_pages():
    pages = ["fine text " * 40, "broken \ufffd glyph " * 40, "x"]
    report = quality_report(pages)
    assert report["pages_with_garbled_glyphs"] == [2]
    assert report["pages_nearly_empty"] == [3]


def test_private_use_characters_count_as_garbled():
    assert quality_report(["text \ue001 text " * 40])["pages_with_garbled_glyphs"] == [1]


def test_glyph_names_and_ligatures_are_detected():
    pages = ["Figure /one.oldstyle./five.oldstyle shows /R.c2sc/E.c2sc", "the \ufb01rst page", "clean text"]
    report = quality_report(pages)
    assert report["pages_with_glyph_names"] == 1
    assert report["pages_with_ligatures"] == 1


def test_urls_are_not_glyph_names():
    # A real bug found on the book: '/creativecommons.org' and '/github.com' were reported as extraction damage.
    assert quality_report(["see http://creativecommons.org/licenses and /github.com/jeffgerickson"])["pages_with_glyph_names"] == 0


def test_ordinary_slashes_are_not_glyph_names():
    # Fractions, paths and complexity like n/2 or O(n/log n) must not be reported as extraction damage.
    assert quality_report(["T(n) = 2T(n/2) + n/log n and a/b/c paths"])["pages_with_glyph_names"] == 0


def test_math_symbols_are_counted_but_not_treated_as_errors():
    report = quality_report(["T(n) \u2264 2T(n/2) + \u03a3 n " * 20])
    assert report["pages_with_math_symbols"] == 1 and report["pages_with_garbled_glyphs"] == []
    assert MATH_SYMBOLS.search("\u2211")


def test_cli_prints_a_summary(tiny_pdf, capsys):
    assert main([str(tiny_pdf), "--page", "2"]) == 0
    out = capsys.readouterr().out
    assert "Pages: 6" in out and "Chapter 1: Recursion" in out and "extracted text of page 2" in out
