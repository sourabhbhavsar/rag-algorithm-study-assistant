from rag.chunk import Chunk
from rag.generate import Answer, Claim
from rag.verify import MIN_QUOTE_WORDS, normalize, verify_answer, word_ratio
from rag.vectors import Hit

EDIT = ("The edit distance between two strings is the minimum number of letter insertions, letter deletions, "
        "and letter substitutions required to transform one string into the other.")
SORT = "Mergesort splits the array in half, sorts each half recursively, and then merges the two sorted halves."
GARBLED = "Edit(i, j) = \u2212 1) + 1 min{ Edit(i \u2212 1, j) + 1, Edit(i, j \u2212 1) + 1 }"
INTRO = "We conclude that the Edit function satisfies the following recurrence:"


def hit(rank, text):
    chunk = Chunk(chunk_id=f"c{rank}", strategy="structure", chapter=3, chapter_title="Dynamic Programming",
                  section_id="3.7", section_title="Edit Distance", kind="section", advanced=False, printed_start=1,
                  printed_end=1, text=text, words=len(text.split()), touches=["3.7"])
    return Hit(rank=rank, score=0.8, chunk=chunk)


HITS = [hit(1, EDIT), hit(2, SORT), hit(3, f"{INTRO}\n{GARBLED}")]


def answer(*claims):
    """claims: (claim text, passage number, quote)"""
    return Answer("q", "text", HITS, "grounded", [Claim(*c) for c in claims], "evidence")


GOOD_QUOTE = "the minimum number of letter insertions, letter deletions"


def test_a_real_quote_verifies_even_with_different_spacing_case_and_quote_marks():
    quote = "the  minimum number of LETTER insertions, letter deletions,\nand letter substitutions"
    result = verify_answer(answer(("It counts edits.", 1, quote)))
    assert result.fully_verified and result.claims[0].status == "verified"


def test_a_made_up_quote_is_not_found():
    result = verify_answer(answer(("It uses a heap.", 1, "a binary heap stores the smallest element at the root")))
    assert not result.fully_verified and result.claims[0].status == "quote_not_found" and result.fabricated == 1


def test_a_quote_taken_from_the_wrong_passage_does_not_count():
    result = verify_answer(answer(("It counts edits.", 2, GOOD_QUOTE)))
    assert result.claims[0].status == "quote_not_found"


def test_a_quote_that_is_too_short_proves_nothing():
    quote = "edit distance"
    assert len(quote.split()) < MIN_QUOTE_WORDS
    result = verify_answer(answer(("It counts edits.", 1, quote)))
    assert result.claims[0].status == "too_short" and result.fabricated == 0


def test_a_missing_quote_is_too_short():
    assert verify_answer(answer(("It counts edits.", 1, ""))).claims[0].status == "too_short"


def test_citing_a_passage_that_was_never_sent_is_invalid():
    result = verify_answer(answer(("Something.", 7, "a quote that is long enough to be checked fully")))
    assert result.claims[0].status == "invalid_passage"


def test_every_claim_is_checked_on_its_own_and_one_bad_claim_fails_the_answer():
    result = verify_answer(answer(("Edits are counted.", 1, GOOD_QUOTE),
                                  ("Halves are merged.", 2, "splits the array in half, sorts each half recursively"),
                                  ("A heap is used.", 2, "this sentence was invented by the model and appears nowhere")))
    assert [c.status for c in result.claims] == ["verified", "verified", "quote_not_found"]
    assert result.verified_claims == 2 and not result.fully_verified


def test_all_claims_verified_means_fully_verified():
    result = verify_answer(answer(("Edits are counted.", 1, GOOD_QUOTE),
                                  ("Halves are merged.", 2, "splits the array in half, sorts each half recursively")))
    assert result.fully_verified


def test_a_garbled_formula_that_exists_in_the_passage_cannot_count_as_proof():
    result = verify_answer(answer(("The recurrence is minimized.", 3, "Edit(i, j) = \u2212 1) + 1 min{ Edit(i \u2212 1, j) + 1,")))
    assert result.claims[0].status == "garbled" and result.fabricated == 0 and not result.fully_verified


def test_a_real_sentence_that_does_not_support_the_claim_still_passes_the_existence_check():
    """Existence is all this layer proves. Whether the quote supports the claim is the judge's job."""
    result = verify_answer(answer(("The last operation is minimized.", 3, INTRO)))
    assert result.fully_verified


def test_word_ratio_separates_sentences_from_scrambled_formulas():
    assert word_ratio(GOOD_QUOTE) == 1.0
    assert word_ratio("Edit(i, j) = \u2212 1) + 1") == 0.0
    assert word_ratio("") == 0.0


def test_the_reason_always_says_why_an_answer_is_not_verified():
    ok = verify_answer(answer(("Edits are counted.", 1, GOOD_QUOTE)))
    assert "all 1 claims" in ok.reason
    bad = verify_answer(answer(("Edits are counted.", 1, GOOD_QUOTE), ("A heap.", 2, "invented words that are nowhere in it")))
    assert bad.reason == "1 of 2 claims not verified: claim 2 (quote not found)"
    assert verify_answer(answer()).reason == "the answer has no claims to check"


def test_a_copying_slip_is_recorded_as_a_near_miss_not_accepted():
    slip = "the minimum number of letter insertions, letter deletions, and letter substitution required to transform"
    result = verify_answer(answer(("It counts edits.", 1, slip)))
    assert result.claims[0].status == "quote_not_found"      # strict: not accepted
    assert result.claims[0].near_miss >= 0.9 and result.near_misses == 1


def test_a_real_invention_is_not_a_near_miss():
    result = verify_answer(answer(("Heaps.", 1, "a binary heap stores the smallest element at the root of a tree")))
    assert result.claims[0].near_miss < 0.9 and result.near_misses == 0


def test_the_report_can_be_stored_in_a_trace():
    report = verify_answer(answer(("It counts edits.", 1, GOOD_QUOTE))).to_dict()
    assert report["fully_verified"] is True and report["claim_status"] == ["verified"]
    assert report["checks"][0]["claim"] == "It counts edits." and report["claims_verified"] == 1


def test_normalize_handles_curly_quotes_dashes_and_soft_hyphens():
    assert normalize("It\u2019s  a \u201cstored\u2013program\u201d\u00ad idea") == "it's a \"stored-program\" idea"
