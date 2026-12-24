import pytest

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


class FakeResponse(dict):
    prompt_eval_count, eval_count, total_duration, load_duration, done_reason = 100, 20, 2_000_000_000, 5_000_000, "stop"


def patch_client(monkeypatch, behaviour):
    import ollama

    class FakeClient:
        def __init__(self, timeout=None):
            self.timeout = timeout
            FakeClient.created_with = timeout

        def chat(self, **kwargs):
            FakeClient.kwargs = kwargs
            return behaviour()

    monkeypatch.setattr(ollama, "Client", FakeClient)
    return FakeClient


def test_the_chat_sends_the_length_cap_and_remembers_what_the_call_cost(monkeypatch):
    from rag.generate import OllamaChat
    client = patch_client(monkeypatch, lambda: FakeResponse(message={"content": "hello [1]"}))
    chat = OllamaChat("m", timeout=30, max_tokens=123)
    assert chat([{"role": "user", "content": "q"}]) == "hello [1]"
    assert client.created_with == 30 and client.kwargs["options"]["num_predict"] == 123
    assert chat.last_stats["output_tokens"] == 20 and chat.last_stats["total_ms"] == 2000.0
    assert chat.last_stats["done_reason"] == "stop"


def test_a_timeout_becomes_a_clear_error_instead_of_an_endless_wait(monkeypatch):
    import httpx
    from rag.generate import ModelTimeout, OllamaChat

    def stall():
        raise httpx.ReadTimeout("no reply")

    patch_client(monkeypatch, stall)
    with pytest.raises(ModelTimeout, match="did not answer within 5 s"):
        OllamaChat("m", timeout=5)([{"role": "user", "content": "q"}])
    assert issubclass(ModelTimeout, RuntimeError)


def test_from_setup_uses_the_setups_model_timeout_and_cap():
    from rag.generate import OllamaChat
    from rag.setups import Setup
    chat = OllamaChat.from_setup(Setup(name="t", llm="other:7b", llm_timeout_s=60, llm_max_tokens=300))
    assert (chat.model, chat.timeout, chat.max_tokens) == ("other:7b", 60, 300)


def test_a_claims_reply_becomes_an_answer_with_markers_added_by_code():
    from rag.generate import Claim, parse_evidence_reply
    reply = ('{"claims": [{"claim": "Edit distance counts edits.", "passage": 1, "quote": "the minimum number of edits"},'
             ' {"claim": "It is computed by recursion.", "passage": 3, "quote": "a recursive formula"}], "not_covered": false}')
    text, claims, error = parse_evidence_reply(reply)
    assert text == "Edit distance counts edits. [1] It is computed by recursion. [3]" and error is None
    assert claims[0] == Claim("Edit distance counts edits.", 1, "the minimum number of edits")


def test_a_marker_the_model_wrote_inside_a_claim_is_not_doubled():
    from rag.generate import parse_evidence_reply
    reply = '{"claims": [{"claim": "It counts edits [1].", "passage": 1, "quote": "q"}], "not_covered": false}'
    text, _, _ = parse_evidence_reply(reply)
    assert text == "It counts edits. [1]"


def test_not_covered_in_the_evidence_format_becomes_the_abstention_marker():
    from rag.generate import answer_from_reply
    answer = answer_from_reply("q", '{"claims": [], "not_covered": true}', [], "evidence")
    assert answer.abstained and answer.format_error is None and answer.claims == []


def test_the_citations_of_an_evidence_answer_come_from_its_claims():
    from rag.generate import answer_from_reply
    reply = '{"claims": [{"claim": "A.", "passage": 2, "quote": "q"}, {"claim": "B.", "passage": 1, "quote": "q"}], "not_covered": false}'
    answer = answer_from_reply("q", reply, HITS, "evidence")
    assert answer.cited == [2, 1] and not answer.invalid_citations


@pytest.mark.parametrize("reply, fragment", [
    ("not json at all", "not valid JSON"),
    ("[1, 2]", "not an object"),
    ('{"claims": [{"claim": "x", "passage": "one"}], "not_covered": false}', "wrong shape"),
    ('{"claims": [], "not_covered": false}', "no claims"),
    ('{"claims": [{"claim": "  ", "passage": 1, "quote": "q"}], "not_covered": false}', "no claims"),
])
def test_an_unreadable_evidence_reply_is_reported_not_guessed(reply, fragment):
    from rag.generate import answer_from_reply
    answer = answer_from_reply("q", reply, [], "evidence")
    assert fragment in answer.format_error and answer.claims == []


def test_the_evidence_prompt_asks_for_exact_quotes_and_the_prose_prompt_does_not():
    from rag.generate import grounded_messages
    assert "EXACTLY" in grounded_messages("q", HITS, "evidence")[0]["content"]
    assert "EXACTLY" not in grounded_messages("q", HITS)[0]["content"]


def test_the_chat_asks_ollama_for_the_schema_only_when_given_one(monkeypatch):
    from rag.generate import EVIDENCE_SCHEMA, OllamaChat
    client = patch_client(monkeypatch, lambda: FakeResponse(message={"content": "{}"}))
    chat = OllamaChat("m")
    chat([{"role": "user", "content": "q"}])
    assert "format" not in client.kwargs
    chat([{"role": "user", "content": "q"}], schema=EVIDENCE_SCHEMA)
    assert client.kwargs["format"] == EVIDENCE_SCHEMA
