from rag.chunk import Chunk
from rag.generate import (NOT_COVERED, answer_closed_book, answer_grounded, closed_book_messages,
                          grounded_messages, parse_citations, passages_block)
from rag.vectors import Hit


def hit(rank, section, text):
    chunk = Chunk(chunk_id=f"{section}-001", strategy="structure", chapter=3, chapter_title="Dynamic Programming",
                  section_id=section, section_title="Edit Distance", kind="section", advanced=False,
                  printed_start=113, printed_end=114, text=text, words=len(text.split()))
    return Hit(rank=rank, score=0.8, chunk=chunk)


HITS = [hit(1, "3.7", "Edit distance counts insertions."), hit(2, "3.8", "Subset sum is different.")]


def test_passages_are_numbered_and_carry_their_citation():
    block = passages_block(HITS)
    assert block.startswith("[1] Chapter 3, Section 3.7")
    assert "[2] Chapter 3, Section 3.8" in block
    assert "Edit distance counts insertions." in block


def test_grounded_prompt_contains_rules_passages_and_question():
    system, user = grounded_messages("What is edit distance?", HITS)
    assert system["role"] == "system" and NOT_COVERED in system["content"]
    assert "[1]" in user["content"] and "Question: What is edit distance?" in user["content"]


def test_closed_book_prompt_has_no_passages():
    messages = closed_book_messages("What is edit distance?")
    assert "[1]" not in " ".join(m["content"] for m in messages)


def test_parse_citations_order_dedupe_and_groups():
    assert parse_citations("A [2]. B [1][2]. C [3, 1].") == [2, 1, 3]
    assert parse_citations("no citations here") == []
    assert parse_citations("array index a[0] is not a citation word") == [0]    # parsed; validity is checked later


def test_answer_reports_sources_and_invented_citations():
    answer = answer_grounded("q", HITS, chat=lambda messages: "It counts edits [1]. Also see [5].")
    assert answer.cited == [1, 5]
    assert answer.invalid_citations == [5]
    assert [n for n, _ in answer.sources()] == [1]
    assert not answer.abstained


def test_abstention_is_detected_case_insensitively():
    answer = answer_grounded("q", HITS, chat=lambda messages: "Not covered")
    assert answer.abstained and answer.cited == []


def test_closed_book_answer_has_no_hits_and_receives_only_the_question():
    seen = []
    answer = answer_closed_book("q?", chat=lambda messages: seen.append(messages) or "memory answer")
    assert answer.mode == "closed-book" and answer.hits == [] and answer.text == "memory answer"
    assert seen[0][-1]["content"] == "q?"
