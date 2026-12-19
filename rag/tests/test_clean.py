from collections import Counter

from rag.clean import (build_vocab, clean_book, dedent, dehyphenate, normalize_unicode, split_header_and_number)


# ---------- unicode ----------

def test_ligatures_become_plain_letters():
    assert normalize_unicode("the \ufb01rst \ufb02oor and a\ufb03x") == "the first floor and affix"


def test_combining_accent_is_composed_into_one_character():
    # poppler returns 'n' + U+0307 (combining dot); search needs the single character 'ṅ'
    assert normalize_unicode("Pin\u0307gala") == "Pi\u1e45gala"


def test_advanced_section_marker_survives_normalization():
    # NFKC would turn 'ª' into 'a'. We deliberately do not use NFKC.
    assert normalize_unicode("\u00aa1.8. Linear-Time Selection").startswith("\u00aa")


# ---------- headers and page numbers ----------

def test_chapter_header_and_page_number_are_split_off():
    header, body, printed = split_header_and_number("   1. RECURSION\n\n   Body text here.\n\n   26\n")
    assert header == "1. RECURSION" and printed == 26
    assert "Body text here." in body and "RECURSION" not in body and "26" not in body


def test_section_header_has_a_period_after_the_number():
    header, body, _ = split_header_and_number("3.5. Warning: Greed is Stupid\n\nbody\n\n107\n")
    assert header == "3.5. Warning: Greed is Stupid" and "Greed" not in body


def test_header_with_advanced_section_marker():
    header, _, _ = split_header_and_number("\u00aa1.8. Linear-Time Selection\n\nbody\n\n35\n")
    assert header == "\u00aa1.8. Linear-Time Selection"


def test_exercises_running_header_is_removed():
    header, body, _ = split_header_and_number("Exercises\nof ExtractMax. Under the reasonable assumption\n\n17\n")
    assert header == "Exercises" and body.strip().startswith("of ExtractMax")


def test_a_real_heading_without_a_period_is_not_a_header():
    # In the body a heading reads '3.5    Warning: Greed is Stupid' with NO period after the number.
    header, body, _ = split_header_and_number("3.5    Warning: Greed is Stupid\nIf we are lucky...\n\n107\n")
    assert header is None and "Warning: Greed is Stupid" in body


def test_chapter_opening_page_with_an_epigraph_keeps_its_first_line():
    header, body, _ = split_header_and_number("The control of a large force is the same principle\n\nbody\n\n21\n")
    assert header is None and body.startswith("The control")


def test_only_a_bare_number_is_a_page_number():
    _, body, printed = split_header_and_number("1. RECURSION\n\nsome text\nFigure 1.4\n")
    assert printed is None and "Figure 1.4" in body


def test_unnumbered_and_empty_pages():
    assert split_header_and_number("") == (None, "", None)
    assert split_header_and_number("  \n \n") == (None, "", None)


# ---------- margins ----------

def test_dedent_removes_the_margin_but_keeps_relative_indentation():
    body = "      Hanoi(n, src, dst, tmp):\n         if n > 0\n            move disk"
    assert dedent(body) == "Hanoi(n, src, dst, tmp):\n   if n > 0\n      move disk"


def test_dedent_collapses_blank_runs_and_strips_trailing_spaces():
    assert dedent("  a   \n\n\n\n  b") == "a\n\nb"


# ---------- hyphenation ----------

def vocab_of(*words):
    return Counter({w: 1 for w in words})


def test_split_word_is_joined_when_the_joined_word_exists_elsewhere():
    text, joined, kept = dehyphenate("unrolling the recur-\nsion is not helpful", vocab_of("recursion"))
    assert "recursion is not helpful" in text and (joined, kept) == (1, 0)


def test_real_compound_keeps_its_hyphen():
    text, joined, kept = dehyphenate("general-purpose stored-\nprogram computers", vocab_of("stored", "program"))
    assert "stored-program computers" in text and (joined, kept) == (0, 1)


def test_rare_split_word_is_joined_when_the_left_piece_is_not_a_word():
    # 'manufactured' appears only once in the book, so signal 1 cannot help; but 'manu' is not a word anywhere.
    text, joined, _ = dehyphenate("goods were manu-\nfactured abroad", vocab_of("goods", "were", "abroad"))
    assert "manufactured abroad" in text and joined == 1


def test_short_left_pieces_are_not_guessed_at():
    # 'kd' could be a prefix or a name; with only 2 letters we keep the hyphen.
    text, joined, kept = dehyphenate("a kd-\ntree index", vocab_of("index"))
    assert "kd-tree index" in text and (joined, kept) == (0, 1)


def test_vocab_ignores_the_fragments_around_a_line_end_hyphen():
    vocab = build_vocab(["goods were manu-\nfactured abroad and recursion"])
    assert "manu" not in vocab and "factured" not in vocab and vocab["recursion"] == 1


def test_hyphen_before_an_uppercase_or_number_is_left_alone():
    text, joined, kept = dehyphenate("a non-\nRecursive case and x-\n5", vocab_of("nonrecursive"))
    assert "non-\nRecursive" in text and (joined, kept) == (0, 0)


def test_vocab_counts_lowercase_words():
    assert build_vocab(["Recursion is recursion.", "the end"])["recursion"] == 2


# ---------- the whole pipeline ----------

def test_clean_book_runs_every_step_and_keeps_both_page_numbers():
    pages = [
        "      1. RECURSION\n\n      The \ufb01rst recur-\n      sion is simple.\n\n      26\n",
        # 'stored' and 'program' occur as ordinary words in the same book, so 'Stored-/program' is a real compound.
        "      1.4. Mergesort\n\n      A recursion appears. Stored-\n      program machines keep a stored list "
        "and a program.\n\n      27\n",
    ]
    cleaned, stats = clean_book(pages)
    assert [(p.pdf_page, p.printed_page) for p in cleaned] == [(1, 26), (2, 27)]
    assert cleaned[0].header == "1. RECURSION" and cleaned[1].header == "1.4. Mergesort"
    assert "The first recursion is simple." in cleaned[0].text.replace("\n", " ")
    assert stats["ligatures_replaced"] == 1 and stats["headers_removed"] == 2 and stats["page_numbers_found"] == 2
    assert stats["hyphens_joined"] == 1
