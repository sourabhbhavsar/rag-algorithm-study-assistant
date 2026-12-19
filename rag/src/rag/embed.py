"""Embeddings: turn text into a vector so that similar meanings end up close together.

R0 only needs two things from this file: a way to embed text with the local model, and a smoke test that proves
the embedding path works before R2 builds search on top of it.

Usage:
    ollama pull nomic-embed-text
    python -m rag.embed          # runs the smoke test
"""
from __future__ import annotations

import sys
from typing import Callable

import numpy as np

DEFAULT_MODEL = "nomic-embed-text"

# An embedder takes a list of strings and returns one vector per string. Passing it around as a function
# lets tests use a fake instead of needing Ollama running.
Embedder = Callable[[list[str]], np.ndarray]


def ollama_embed(texts: list[str], model: str = DEFAULT_MODEL) -> np.ndarray:
    """Embed with the local Ollama server. Returns an array of shape (len(texts), dimension).

    truncate=False: if a text is longer than the model's context window, raise an error instead of silently embedding
    only its beginning (which would index a long, code-heavy chunk incompletely without anyone noticing).
    """
    import ollama

    response = ollama.embed(model=model, input=texts, truncate=False)
    return np.array(response["embeddings"], dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: 1.0 means pointing the same way (same meaning), around 0 means unrelated.

    It compares direction, not length, so a long passage and a short one about the same thing can still match.
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Two sentences with the same meaning in different words, and one about something else entirely.
SAME_MEANING = ("A binary heap supports insertion in logarithmic time.",
                "Inserting a new element into a binary heap takes O(log n) time.")
DIFFERENT = "The recipe calls for two cups of flour and a pinch of salt."


def smoke_test(embed: Embedder = ollama_embed) -> dict:
    """Check the embedding path: right shape, finite numbers, and related text scores higher than unrelated text.

    Returns the measurements so the caller (and the tests) can decide what to do with them.
    """
    vectors = embed([SAME_MEANING[0], SAME_MEANING[1], DIFFERENT])
    related = cosine(vectors[0], vectors[1])
    unrelated = cosine(vectors[0], vectors[2])
    return {
        "dimension": int(vectors.shape[1]),
        "finite": bool(np.isfinite(vectors).all()),
        "related": round(related, 3),
        "unrelated": round(unrelated, 3),
        "ok": bool(np.isfinite(vectors).all() and related > unrelated),
    }


def main() -> int:
    try:
        result = smoke_test()
    except Exception as exc:  # most likely: Ollama not running, or the model was not pulled
        print(f"Could not embed: {exc}\nIs Ollama running, and did you run `ollama pull {DEFAULT_MODEL}`?")
        return 1
    print(f"model={DEFAULT_MODEL}  dimension={result['dimension']}")
    print(f"similarity, same meaning : {result['related']}")
    print(f"similarity, unrelated    : {result['unrelated']}")
    print("PASS" if result["ok"] else "FAIL: related text should score higher than unrelated text")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
