import json

import pytest

from rag.setups import DEFAULT_SETUPS, TEXT_KINDS, Setup, get_setup, load_setups, parse_setups


def test_a_setup_states_only_what_differs_from_the_defaults():
    setups, default = parse_setups({"setups": {"vector": {}, "rerank": {"retriever": "rerank"}}})
    assert setups["vector"].retriever == "vector" and setups["vector"].strategy == "structure"
    assert setups["rerank"].retriever == "rerank" and setups["rerank"].pool == 20
    assert default == "vector"                                  # the first one, when none is named


def test_the_name_comes_from_the_key():
    setups, _ = parse_setups({"setups": {"my-setup": {"k": 3}}})
    assert setups["my-setup"].name == "my-setup" and setups["my-setup"].k == 3


def test_a_misspelt_field_is_rejected_not_ignored():
    with pytest.raises(ValueError, match="unknown field.*retreiver"):
        parse_setups({"setups": {"a": {"retreiver": "bm25"}}})


@pytest.mark.parametrize("body, message", [
    ({"retriever": "magic"}, "retriever must be one of"),
    ({"strategy": "paragraphs"}, "strategy must be one of"),
    ({"variant": "fancy"}, "variant must be one of"),
    ({"first_stage": "bm25"}, "first_stage must be one of"),
    ({"k": 0}, "must be positive"),
    ({"retriever": "rerank", "pool": 3, "k": 5}, "pool .* at least k"),
])
def test_invalid_values_are_rejected_with_the_setup_name(body, message):
    with pytest.raises(ValueError, match=message):
        parse_setups({"setups": {"bad": body}})


def test_the_file_needs_setups_and_a_valid_default():
    with pytest.raises(ValueError, match="non-empty"):
        parse_setups({"setups": {}})
    with pytest.raises(ValueError, match="not one of"):
        parse_setups({"default": "nope", "setups": {"a": {}}})


def test_exercises_are_excluded_unless_asked_for():
    assert Setup().kinds == TEXT_KINDS
    assert Setup(exercises=True).kinds is None


def test_get_setup_names_the_alternatives_when_the_name_is_wrong(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"default": "b", "setups": {"a": {}, "b": {"k": 3}}}))
    assert get_setup(None, path).name == "b"
    assert get_setup("a", path).k == 5
    with pytest.raises(ValueError, match="available: a, b"):
        get_setup("zzz", path)


def test_the_committed_setups_file_is_valid_and_has_the_setups_we_rely_on():
    setups, default = load_setups(DEFAULT_SETUPS)
    assert default in setups
    assert {"vector", "bm25", "hybrid", "rerank"} <= set(setups)
    assert setups["rerank"].retriever == "rerank"
    assert all(s.note for s in setups.values())               # every experiment says what it is for


def test_model_safeguards_have_sane_defaults_and_are_validated():
    s = Setup()
    assert s.llm_timeout_s == 180 and s.llm_max_tokens == 800
    with pytest.raises(ValueError, match="must be positive"):
        Setup(name="bad", llm_timeout_s=0)


def test_the_answer_format_is_validated_and_the_evidence_setups_exist():
    assert Setup().answer_format == "prose"
    with pytest.raises(ValueError, match="answer_format must be one of"):
        Setup(name="bad", answer_format="essay")
    setups, _ = load_setups(DEFAULT_SETUPS)
    assert setups["rerank-evidence"].answer_format == "evidence" and setups["rerank-evidence"].retriever == "rerank"
