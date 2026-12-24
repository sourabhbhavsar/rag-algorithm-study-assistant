import pytest

from rag.generate import ModelTimeout
from rag.judge import JUDGE_SCHEMA, judge_claim, judge_messages, parse_verdict
from rag.judge_eval import agreement, confusion, recall, run
from rag.label_sample import read_items

ITEM = {"question": "How long to boil an egg?", "claim": "Nine minutes.", "quote": "Boil the egg for nine minutes."}


def test_the_prompt_gives_the_judge_only_the_question_claim_and_quote():
    system, user = judge_messages(**ITEM)
    for text in ITEM.values():
        assert text in user["content"]
    assert '"relevant"' in system["content"] and '"says_claim"' in system["content"]


def reply(relevant, says_claim):
    return (f'{{"relevance_reason": "about boiling", "relevant": {str(relevant).lower()}, '
            f'"support_reason": "it says nine", "says_claim": {str(says_claim).lower()}}}')


@pytest.mark.parametrize("relevant, says_claim, label", [(True, True, "supported"), (True, False, "not_supported"),
                                                         (False, False, "irrelevant"), (False, True, "irrelevant")])
def test_the_label_is_decided_by_code_from_the_two_answers(relevant, says_claim, label):
    v = parse_verdict(reply(relevant, says_claim))
    assert v.label == label and v.error is None and v.reason == "about boiling it says nine"


@pytest.mark.parametrize("bad", ["not json", "[1]", '{"relevant": true}', '{"relevant": "yes", "says_claim": true}',
                                 '{"relevant": true, "says_claim": 1}'])
def test_an_unusable_verdict_is_reported_not_guessed(bad):
    v = parse_verdict(bad)
    assert v.label is None and v.error


def test_the_judge_asks_for_the_schema_and_returns_its_verdict():
    seen = {}

    def chat(messages, schema=None):
        seen["schema"] = schema
        return reply(False, False)

    assert judge_claim(**ITEM, chat=chat).label == "irrelevant" and seen["schema"] == JUDGE_SCHEMA


def test_relevance_is_answered_before_support_in_the_schema():
    assert list(JUDGE_SCHEMA["properties"]) == ["relevance_reason", "relevant", "support_reason", "says_claim"]


def test_agreement_confusion_and_recall():
    pairs = [("supported", "supported"), ("supported", "irrelevant"), ("irrelevant", "irrelevant"),
             ("not_supported", None)]
    assert agreement(pairs) == 0.5
    matrix = confusion(pairs)
    assert matrix["supported"] == {"supported": 1, "irrelevant": 1} and matrix["not_supported"] == {"unreadable": 1}
    assert recall(matrix)["supported"] == 0.5 and recall(matrix)["irrelevant"] == 1.0


def test_a_judge_timeout_is_a_missing_verdict_not_a_crash():
    def chat(messages, schema=None):
        raise ModelTimeout("slow")

    verdicts = run({"L01": ITEM}, {"L01": "supported"}, chat)
    assert verdicts["L01"].label is None and "slow" in verdicts["L01"].error


def test_items_are_read_back_from_the_labelling_file():
    text = ('## L01\nQuestion: How long?\nClaim: Nine minutes.\nQuote: "Boil the egg for nine minutes."\n'
            'Source: Chapter 1\nlabel: supported\n\n## L02\nQuestion: q2\nClaim: c2\nQuote: "line one\nline two"\n'
            'Source: Chapter 2\nlabel: \n')
    items = read_items(text)
    assert items["L01"] == ITEM | {"question": "How long?"}
    assert items["L02"]["quote"] == "line one\nline two"
