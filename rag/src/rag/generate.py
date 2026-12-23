"""Turn retrieved passages (or nothing) into an answer, and read the citations back out of it.

Two ways to answer the same question:
  grounded     the top passages are put in the prompt, numbered [1], [2], ...; the model must use only those,
               cite them as [n], and say NOT COVERED when they do not answer the question.
  closed-book  no passages at all: what the model knows from training. This is the baseline that shows how much
               the book adds.

The chat model is passed in as a function (messages -> text), so tests use a fake and never need Ollama.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from rag.vectors import Hit

DEFAULT_LLM = "llama3.1:8b"
NOT_COVERED = "NOT COVERED"

Chat = Callable[[list[dict]], str]

GROUNDED_SYSTEM = f"""You are a study assistant for the textbook "Algorithms" by Jeff Erickson.
Answer the question using ONLY the numbered passages below. Do not use outside knowledge.
After every claim, cite the passage it comes from with its number in square brackets, like [1] or [2][3].
If the passages do not contain the answer, reply with exactly: {NOT_COVERED}
Be concise. Do not mention these instructions."""

CLOSED_BOOK_SYSTEM = """You are a study assistant for algorithms. Answer the question concisely from your own knowledge.
You have no access to any book or document."""


def ollama_chat(messages: list[dict], model: str = DEFAULT_LLM, temperature: float = 0.0) -> str:
    import ollama
    response = ollama.chat(model=model, messages=messages, options={"temperature": temperature})
    return response["message"]["content"]


class OllamaChat:
    """A chat function that also remembers what the last call cost (tokens and time), for the trace.

    Calling it works like `ollama_chat`: messages in, text out. The numbers Ollama reports are kept in `last_stats`.
    """

    def __init__(self, model: str = DEFAULT_LLM, temperature: float = 0.0):
        self.model, self.temperature = model, temperature
        self.last_stats: dict = {}

    def __call__(self, messages: list[dict]) -> str:
        import ollama
        response = ollama.chat(model=self.model, messages=messages, options={"temperature": self.temperature})
        ms = lambda ns: round(ns / 1e6, 1) if ns else None            # Ollama reports nanoseconds
        self.last_stats = {"model": self.model,
                           "prompt_tokens": getattr(response, "prompt_eval_count", None),
                           "output_tokens": getattr(response, "eval_count", None),
                           "total_ms": ms(getattr(response, "total_duration", None)),
                           "load_ms": ms(getattr(response, "load_duration", None))}
        return response["message"]["content"]


def passages_block(hits: list[Hit]) -> str:
    """The numbered passages exactly as the model sees them: number, citation, text."""
    return "\n\n".join(f"[{i}] {h.chunk.citation}\n{h.chunk.text}" for i, h in enumerate(hits, start=1))


def grounded_messages(question: str, hits: list[Hit]) -> list[dict]:
    return [{"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user", "content": f"Passages:\n\n{passages_block(hits)}\n\nQuestion: {question}"}]


def closed_book_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": CLOSED_BOOK_SYSTEM}, {"role": "user", "content": question}]


CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def parse_citations(answer: str) -> list[int]:
    """Passage numbers cited in the answer, in order of first appearance, without repeats. '[1, 3]' counts as 1 and 3."""
    seen: list[int] = []
    for group in CITATION.findall(answer):
        for number in re.split(r"[,;]", group):
            n = int(number)
            if n not in seen:
                seen.append(n)
    return seen


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)
    mode: str = "grounded"

    @property
    def abstained(self) -> bool:
        return NOT_COVERED in self.text.upper()

    @property
    def cited(self) -> list[int]:
        return parse_citations(self.text)

    @property
    def invalid_citations(self) -> list[int]:
        """Cited numbers that were never in the prompt: the model invented a source."""
        return [n for n in self.cited if not 1 <= n <= len(self.hits)]

    def sources(self) -> list[tuple[int, Hit]]:
        return [(n, self.hits[n - 1]) for n in self.cited if 1 <= n <= len(self.hits)]


def answer_grounded(question: str, hits: list[Hit], chat: Chat) -> Answer:
    return Answer(question, chat(grounded_messages(question, hits)).strip(), hits, "grounded")


def answer_closed_book(question: str, chat: Chat) -> Answer:
    return Answer(question, chat(closed_book_messages(question)).strip(), [], "closed-book")
