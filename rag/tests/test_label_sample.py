import pytest

from rag.chunk import Chunk
from rag.label_sample import choose, read_labels, render, verified_claims

TEXT = "the quick brown fox jumps over the lazy dog every single morning"


def chunk(cid):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id="1.1", section_title="T",
                 kind="section", advanced=False, printed_start=5, printed_end=5, text=TEXT, words=11, touches=["1.1"])


ROWS = [{"id": "q1", "question": "what?", "answer": "A. [1]", "sources": ["a-001"],
         "claims": [{"claim": "A fox jumps.", "passage": 1, "quote": "the quick brown fox jumps over the lazy dog"},
                    {"claim": "Invented.", "passage": 1, "quote": "a sentence that is not in the passage at all"}]}]


def test_only_claims_whose_quote_exists_are_candidates():
    found = verified_claims(ROWS, {"a-001": chunk("a-001")})
    assert [f["claim"] for f in found] == ["A fox jumps."] and found[0]["claim_index"] == 0
    assert found[0]["citation"].startswith("Chapter 1")


def candidates():
    return [{"question_id": f"q{i}", "question": "?", "claim": f"c{i}{j}", "quote": "x", "citation": "c", "claim_index": j}
            for i in range(1, 31) for j in range(3)]


def test_the_sample_takes_uncovered_answers_first_then_one_claim_per_covered_question():
    chosen = choose(candidates(), {"q5", "q9"}, total=10, seed=1)
    ids = [c["question_id"] for c in chosen]
    assert len(chosen) == 10 and ids.count("q5") == 2 and ids.count("q9") == 2
    covered = [i for i in ids if i not in ("q5", "q9")]
    assert len(covered) == len(set(covered)) == 6


def test_the_sample_is_reproducible_and_shuffled():
    a, b = choose(candidates(), {"q5"}, total=8, seed=3), choose(candidates(), {"q5"}, total=8, seed=3)
    assert a == b
    assert choose(candidates(), {"q5"}, total=8, seed=4) != a


def test_the_labelling_file_hides_everything_but_the_item():
    text = render(choose(candidates(), {"q5"}, total=4, seed=1))
    assert text.count("## L") == 4 and "label:" in text
    assert "q5" not in text and "covered" not in text.split("## L01")[1]


def test_filled_in_labels_are_read_back_and_blank_ones_skipped():
    text = "# Labels\n\n## L01\nQuestion: x\nlabel: supported\n\n## L02\nQuestion: y\nlabel: N\n\n## L03\nlabel: \n"
    assert read_labels(text) == {"L01": "supported", "L02": "not_supported"}


def test_an_unknown_label_is_an_error_not_a_guess():
    with pytest.raises(ValueError, match="L01"):
        read_labels("## L01\nlabel: maybe\n")
