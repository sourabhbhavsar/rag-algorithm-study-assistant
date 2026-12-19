"""Vectors: embed every chunk once, store the vectors, and search them by hand.

Three pieces:

  EmbedConfig / VARIANTS   WHAT text gets embedded. A vector depends on the model AND on the exact string sent to it,
                           so 'plain', 'prefix' and 'prefix+breadcrumb' are three different sets of vectors. R3 scores them.
  embed_chunks             the indexing step. Each vector is stored under a hash of (model, exact input text), so
                           re-running embeds only chunks whose input changed. Same idea as the chunk content hash in R1.
  VectorIndex              exact (brute-force) search: one matrix multiply, then the top-k.

Vectors are stored at unit length. For unit vectors cosine similarity is just the dot product, which is what makes the
search a single `matrix @ query`. We also record the length the model returned BEFORE normalizing, to learn whether the
model already normalizes (see `EmbedResult.raw_norm_min/max`).

Usage:
    python -m rag.vectors --strategy structure --variant plain
    python -m rag.vectors --strategy all --variant all
"""
from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from rag.chunk import Chunk
from rag.embed import DEFAULT_MODEL, Embedder, ollama_embed
from rag.store import DEFAULT_DB, load_chunks, open_db

SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    input_hash TEXT PRIMARY KEY,     -- sha256 of (model, exact text that was embedded)
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    raw_norm   REAL NOT NULL,        -- the vector's length as the model returned it, before we normalized
    vector     BLOB NOT NULL         -- float32, unit length
);
"""


# ---------------------------------------------------------------------------------------------------------------
# What text do we embed?
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EmbedConfig:
    name: str
    model: str = DEFAULT_MODEL
    doc_prefix: str = ""           # added before every chunk
    query_prefix: str = ""         # added before every question
    breadcrumb: bool = False       # put 'Chapter > Section' in front of the chunk text

    def doc_text(self, chunk: Chunk) -> str:
        body = f"{chunk.breadcrumb}\n{chunk.text}" if self.breadcrumb else chunk.text
        return self.doc_prefix + body

    def query_text(self, question: str) -> str:
        return self.query_prefix + question


# nomic-embed-text was trained with a task prefix on each side: 'search_document: ' for passages and
# 'search_query: ' for questions. Ollama does not add them for us. Whether they help is an R3 measurement.
VARIANTS: dict[str, EmbedConfig] = {
    "plain": EmbedConfig("plain"),
    "prefix": EmbedConfig("prefix", doc_prefix="search_document: ", query_prefix="search_query: "),
    "prefix+breadcrumb": EmbedConfig("prefix+breadcrumb", doc_prefix="search_document: ",
                                     query_prefix="search_query: ", breadcrumb=True),
}


def input_hash(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode("utf-8")).hexdigest()


def ensure_schema(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)


def normalize_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale every row to length 1. Returns (unit rows, original lengths). A zero vector stays zero."""
    norms = np.linalg.norm(matrix, axis=1)
    safe = np.where(norms == 0, 1.0, norms)
    return (matrix / safe[:, None]).astype(np.float32), norms


# ---------------------------------------------------------------------------------------------------------------
# Indexing: embed what is missing
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class EmbedResult:
    embedded: int = 0
    reused: int = 0
    seconds: float = 0.0
    raw_norm_min: float | None = None
    raw_norm_max: float | None = None

    def __str__(self) -> str:
        norms = "" if self.raw_norm_min is None else f", model's own vector lengths {self.raw_norm_min:.3f} to {self.raw_norm_max:.3f}"
        return f"embedded {self.embedded}, reused {self.reused}{norms}"


def embed_chunks(con: sqlite3.Connection, chunks: list[Chunk], config: EmbedConfig, embed: Embedder,
                 batch_size: int = 32) -> EmbedResult:
    """Embed every chunk that has no stored vector yet for this exact input. Safe to re-run."""
    ensure_schema(con)
    have = {row["input_hash"] for row in con.execute("SELECT input_hash FROM vectors WHERE model = ?", (config.model,))}
    wanted: dict[str, str] = {}
    for chunk in chunks:
        text = config.doc_text(chunk)
        wanted.setdefault(input_hash(config.model, text), text)      # identical texts are embedded once
    missing = [(h, t) for h, t in wanted.items() if h not in have]

    result = EmbedResult(reused=len(wanted) - len(missing))
    started = time.time()
    for i in range(0, len(missing), batch_size):
        batch = missing[i:i + batch_size]
        raw = np.asarray(embed([t for _, t in batch]), dtype=np.float32)
        if raw.shape[0] != len(batch):
            raise RuntimeError(f"embedder returned {raw.shape[0]} vectors for {len(batch)} texts")
        unit, norms = normalize_rows(raw)
        with con:
            con.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?,?,?,?,?)",
                [(h, config.model, int(unit.shape[1]), float(n), v.tobytes()) for (h, _), v, n in zip(batch, unit, norms)])
        result.embedded += len(batch)
        lo, hi = float(norms.min()), float(norms.max())
        result.raw_norm_min = lo if result.raw_norm_min is None else min(result.raw_norm_min, lo)
        result.raw_norm_max = hi if result.raw_norm_max is None else max(result.raw_norm_max, hi)
    result.seconds = time.time() - started
    return result


# ---------------------------------------------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Hit:
    rank: int
    score: float
    chunk: Chunk


class VectorIndex:
    """All of one strategy's vectors in one matrix, so a question is compared with every chunk in one multiply."""

    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, config: EmbedConfig):
        if len(chunks) != matrix.shape[0]:
            raise ValueError("one vector per chunk is required")
        self.chunks, self.matrix, self.config = chunks, matrix, config

    @classmethod
    def load(cls, con: sqlite3.Connection, chunks: list[Chunk], config: EmbedConfig) -> "VectorIndex":
        ensure_schema(con)
        rows = []
        for chunk in chunks:
            h = input_hash(config.model, config.doc_text(chunk))
            row = con.execute("SELECT vector, dim FROM vectors WHERE input_hash = ?", (h,)).fetchone()
            if row is None:
                raise LookupError(f"no vector for chunk {chunk.chunk_id}: run `python -m rag.vectors` first")
            rows.append(np.frombuffer(row["vector"], dtype=np.float32))
        return cls(chunks, np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32), config)

    def search(self, query_vector: np.ndarray, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        """Top-k chunks by cosine similarity. `kinds` restricts the search, e.g. {'section', 'intro'} skips exercises."""
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        q, _ = normalize_rows(q)
        if q.shape[1] != self.matrix.shape[1]:
            raise ValueError(f"query has {q.shape[1]} dimensions but the index has {self.matrix.shape[1]}: "
                             "was it embedded with a different model?")
        scores = self.matrix @ q[0]                   # unit vectors, so this dot product IS the cosine similarity
        if kinds is not None:
            allowed = np.array([c.kind in kinds for c in self.chunks])
            scores = np.where(allowed, scores, -np.inf)
        k = min(k, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]     # k best, unordered, without sorting everything
        top = top[np.argsort(-scores[top])]
        return [Hit(rank=r, score=float(scores[i]), chunk=self.chunks[i]) for r, i in enumerate(top, start=1)]

    def ask(self, question: str, embed: Embedder, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        """Embed the question the same way the chunks were embedded, then search."""
        vector = np.asarray(embed([self.config.query_text(question)]), dtype=np.float32)[0]
        return self.search(vector, k=k, kinds=kinds)


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    from rag.chunk import STRATEGIES

    ap = argparse.ArgumentParser(description="Embed the stored chunks (only what is missing).")
    ap.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="structure")
    ap.add_argument("--variant", choices=[*VARIANTS, "all"], default="plain")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args(argv)

    con = open_db(args.db)
    strategies = list(STRATEGIES) if args.strategy == "all" else [args.strategy]
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    embed = partial(ollama_embed, model=args.model)
    for strategy in strategies:
        chunks = load_chunks(con, strategy)
        if not chunks:
            print(f"No chunks for {strategy!r}. Run: python -m rag.ingest --strategy {strategy}")
            return 1
        for name in variants:
            config = EmbedConfig(**{**VARIANTS[name].__dict__, "model": args.model})
            try:
                result = embed_chunks(con, chunks, config, embed)
            except Exception as exc:
                print(f"ERROR embedding {strategy}/{name}: {exc}\nIs Ollama running, and was `ollama pull {args.model}` done?")
                return 1
            print(f"{strategy:<10} {name:<18} {len(chunks):>4} chunks  {result}  ({result.seconds:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
