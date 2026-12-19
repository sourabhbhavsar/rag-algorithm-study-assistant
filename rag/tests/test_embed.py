import numpy as np

from rag.embed import DIFFERENT, SAME_MEANING, cosine, smoke_test


def test_cosine_of_identical_vectors_is_one_and_of_orthogonal_vectors_is_zero():
    a = np.array([1.0, 2.0, 3.0])
    assert abs(cosine(a, a) - 1.0) < 1e-9
    assert abs(cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-9


def test_cosine_ignores_vector_length():
    a = np.array([1.0, 2.0])
    assert abs(cosine(a, a * 10) - 1.0) < 1e-9


def fake_embedder(texts):
    """A stand-in model: the two same-meaning sentences get nearly the same vector, the other sentence a different one."""
    table = {SAME_MEANING[0]: [1.0, 0.1, 0.0], SAME_MEANING[1]: [0.9, 0.2, 0.0], DIFFERENT: [0.0, 0.1, 1.0]}
    return np.array([table[t] for t in texts], dtype=np.float32)


def test_smoke_test_passes_when_related_text_scores_higher():
    result = smoke_test(fake_embedder)
    assert result["ok"] and result["dimension"] == 3 and result["related"] > result["unrelated"]


def test_smoke_test_fails_when_the_model_cannot_tell_related_from_unrelated():
    constant = lambda texts: np.ones((len(texts), 4), dtype=np.float32)   # every text gets the same vector
    assert smoke_test(constant)["ok"] is False


def test_smoke_test_fails_on_non_finite_numbers():
    broken = lambda texts: np.full((len(texts), 3), np.nan, dtype=np.float32)
    assert smoke_test(broken)["ok"] is False
