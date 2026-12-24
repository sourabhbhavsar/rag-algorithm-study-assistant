from rag.evalset import Question
from rag.judge import Verdict
from rag.judge_answers import judge_all, outcomes_of, summarize

QUESTIONS = {"a": Question("a", "steps", "?", ("1.1",), evidence="x"),
             "n": Question("n", "not_covered", "?", (), absent=("y",))}
ROWS = [{"id": "a", "claims": [{}, {}, {}]},        # three claims
        {"id": "n", "claims": [{}, {}]},            # answered although the book does not cover it
        {"id": "b", "claims": []}]                  # an abstention
QUESTIONS["b"] = Question("b", "steps", "?", ("1.1",), evidence="x")
VERIFIED = {("a", 0), ("a", 1), ("n", 0), ("n", 1)}                     # a#2 has a quote that is not in its passage
VERDICTS = {("a", 0): Verdict("supported"), ("a", 1): Verdict("not_supported"),
            ("n", 0): Verdict("irrelevant"), ("n", 1): Verdict("supported")}


def test_every_claim_gets_one_outcome():
    assert outcomes_of(ROWS[0], VERIFIED, VERDICTS) == ["supported", "not_supported", "quote_not_found"]


def test_a_verified_claim_without_a_verdict_is_unjudged_not_dropped():
    assert outcomes_of(ROWS[0], VERIFIED, {}) == ["unjudged", "unjudged", "quote_not_found"]


def test_the_summary_separates_answerable_from_not_covered_answers_and_skips_abstentions():
    result = summarize(ROWS, QUESTIONS, VERIFIED, VERDICTS)["summary"]
    assert result["all"]["answers"] == 2 and result["all"]["claims"] == 5
    assert result["answerable"]["supported"] == 1 and result["answerable"]["quote_not_found"] == 1
    assert result["not_covered_answered"]["irrelevant"] == 1 and result["not_covered_answered"]["supported"] == 1
    assert result["all"]["backed_rate"] == 2 / 5
    assert result["all"]["fully_backed_answers"] == 0


def test_an_answer_is_fully_backed_only_when_every_claim_is_supported():
    rows = [{"id": "a", "claims": [{}, {}]}]
    verdicts = {("a", 0): Verdict("supported"), ("a", 1): Verdict("supported")}
    result = summarize(rows, QUESTIONS, {("a", 0), ("a", 1)}, verdicts)
    assert result["summary"]["all"]["fully_backed_answers"] == 1 and result["per_question"][0]["fully_backed"]


CANDIDATES = [{"question_id": "a", "claim_index": i, "question": "?", "claim": f"c{i}", "quote": "q"} for i in range(3)]


def reply(label):
    relevant, says = {"supported": (True, True), "not_supported": (True, False), "irrelevant": (False, False)}[label]
    return f'{{"relevance_reason": "r", "relevant": {str(relevant).lower()}, "support_reason": "s", "says_claim": {str(says).lower()}}}'


def test_verdicts_are_cached_so_a_stopped_run_resumes_without_asking_again(tmp_path):
    cache, calls = tmp_path / "judged.jsonl", []

    def chat(messages, schema=None):
        calls.append(1)
        return reply("supported")

    first = judge_all(CANDIDATES[:2], chat, cache)
    assert len(calls) == 2 and len(first) == 2
    again = judge_all(CANDIDATES, chat, cache)
    assert len(calls) == 3 and len(again) == 3                  # only the one new claim was judged


def test_a_timeout_leaves_the_claim_unjudged_and_uncached(tmp_path):
    from rag.generate import ModelTimeout

    def chat(messages, schema=None):
        raise ModelTimeout("slow")

    cache = tmp_path / "judged.jsonl"
    assert judge_all(CANDIDATES[:1], chat, cache) == {} and cache.read_text() == ""
