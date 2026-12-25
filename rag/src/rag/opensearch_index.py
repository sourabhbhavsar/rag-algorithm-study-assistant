"""R11: the same retrieval, done by OpenSearch instead of our own code.

We already have two retrievers written by hand: BM25 (rag.bm25) and exact vector search (rag.vectors). OpenSearch is
what people actually run: a server that holds the documents, builds an inverted index for keyword search and an HNSW
graph for approximate vector search, and answers both through one query API. This module indexes the SAME chunks and
the SAME stored embeddings into it, so the evaluation can compare like with like.

    python -m rag.opensearch_index            # (re)build the index from data/derived/chunks.sqlite, then run a test query
    python -m rag.evaluate os-bm25 os-vector os-hybrid bm25 vector hybrid

Three things to notice, because they are where the hand-built and the real thing differ:
  * keyword search: OpenSearch scores with BM25 too (same formula), but its analyzer decides what a "word" is.
    We use a standard tokenizer + lowercase + ASCII folding, the closest match to our tokenizer. No stop words.
  * vector search: HNSW is APPROXIMATE (it may miss a true neighbour in exchange for speed). Our numpy search is exact.
    With 573 chunks the difference is invisible; at millions of chunks exact search is too slow and HNSW is the point.
  * score scale: with `cosinesimil` OpenSearch returns (1 + cosine) / 2, so scores sit between 0 and 1.
    Rankings are what we compare, not scores.

Hybrid here is two queries merged with our own RRF (rag.hybrid.rrf), the same merge as the hand-built hybrid, so any
difference comes from the engines, not from the merge. OpenSearch can also do this server-side with a search pipeline.
"""
from __future__ import annotations

import argparse
import os
import sys
from functools import partial

import numpy as np

from rag.chunk import STRATEGIES, Chunk
from rag.embed import DEFAULT_MODEL, ollama_embed
from rag.hybrid import RRF_K, rrf
from rag.store import DEFAULT_DB, load_chunks, open_db
from rag.vectors import VARIANTS, EmbedConfig, Hit, VectorIndex

DEFAULT_URL = "http://localhost:9200"
MODES = ("bm25", "vector", "hybrid")


def index_name(strategy: str, variant: str) -> str:
    """One index per chunking and embedding variant, e.g. 'book-structure-plain'. Index names must be lowercase."""
    return f"book-{strategy}-{variant}".replace("+", "-").lower()


def mapping(dimension: int) -> dict:
    """How each field is stored. The analyzer and the knn_vector method are the two decisions that matter."""
    return {
        "settings": {
            "index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0},   # one node: nothing to replicate to
            "analysis": {"analyzer": {"book_text": {"type": "custom", "tokenizer": "standard",
                                                     "filter": ["lowercase", "asciifolding"]}}},
        },
        "mappings": {"properties": {
            "chunk_id": {"type": "keyword"},
            "kind": {"type": "keyword"},                      # exact values, so a filter on 'section' / 'intro' is cheap
            "content": {"type": "text", "analyzer": "book_text"},
            "embedding": {"type": "knn_vector", "dimension": dimension,
                          "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene",
                                     "parameters": {"m": 16, "ef_construction": 128}}},
        }},
    }


def connect(url: str | None = None):
    """A client for the local server (no TLS, no login: the Docker command in the README disables the security plugin)."""
    try:
        from opensearchpy import OpenSearch
    except ImportError as exc:
        raise RuntimeError("opensearch-py is not installed: pip install opensearch-py") from exc
    return OpenSearch(hosts=[url or os.environ.get("OPENSEARCH_URL", DEFAULT_URL)], timeout=30)


def build_index(client, name: str, chunks: list[Chunk], matrix: np.ndarray, breadcrumb: bool = True) -> int:
    """Drop and recreate the index, then load every chunk with its vector. Returns the number of documents."""
    if client.indices.exists(index=name):
        client.indices.delete(index=name)
    client.indices.create(index=name, body=mapping(matrix.shape[1]))
    lines: list[dict] = []
    for chunk, vector in zip(chunks, matrix):
        text = f"{chunk.breadcrumb}\n{chunk.text}" if breadcrumb else chunk.text
        lines.append({"index": {"_index": name, "_id": chunk.chunk_id}})
        lines.append({"chunk_id": chunk.chunk_id, "kind": chunk.kind, "content": text,
                      "embedding": [float(x) for x in vector]})
    response = client.bulk(body=lines, refresh=True)           # refresh: make the documents searchable now
    if response.get("errors"):
        failed = [item for item in response["items"] if "error" in next(iter(item.values()))]
        raise RuntimeError(f"{len(failed)} documents failed to index, first: {failed[0]}")
    return len(chunks)


class OpenSearchIndex:
    """OpenSearch behind the same `ask` call as VectorIndex, BM25Index and HybridIndex, so setups can swap them."""

    def __init__(self, client, chunks: list[Chunk], config: EmbedConfig, mode: str = "hybrid",
                 index: str = "", pool: int = 20, rrf_k: int = RRF_K):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.client, self.config, self.mode, self.pool, self.rrf_k = client, config, mode, pool, rrf_k
        self.index = index
        self.by_id = {c.chunk_id: c for c in chunks}
        if not client.indices.exists(index=self.index):
            raise LookupError(f"no OpenSearch index {self.index!r}: run `python -m rag.opensearch_index` first")

    @staticmethod
    def _filter(kinds: set[str] | None) -> list[dict]:
        return [{"terms": {"kind": sorted(kinds)}}] if kinds is not None else []

    def _hits(self, response: dict) -> list[Hit]:
        found = [h for h in response["hits"]["hits"] if h["_id"] in self.by_id]
        return [Hit(rank=r, score=float(h["_score"]), chunk=self.by_id[h["_id"]]) for r, h in enumerate(found, start=1)]

    def keyword(self, question: str, k: int, kinds: set[str] | None) -> list[Hit]:
        body = {"size": k, "_source": False,
                "query": {"bool": {"must": [{"match": {"content": question}}], "filter": self._filter(kinds)}}}
        return self._hits(self.client.search(index=self.index, body=body))

    def semantic(self, question: str, embed, k: int, kinds: set[str] | None) -> list[Hit]:
        vector = np.asarray(embed([self.config.query_text(question)]), dtype=np.float32)[0]
        vector = vector / np.linalg.norm(vector)                 # same unit length the stored vectors have
        clause: dict = {"vector": [float(x) for x in vector], "k": k}
        if kinds is not None:
            clause["filter"] = {"bool": {"filter": self._filter(kinds)}}   # filtered DURING the graph walk, not after
        body = {"size": k, "_source": False, "query": {"knn": {"embedding": clause}}}
        return self._hits(self.client.search(index=self.index, body=body))

    def ask(self, question: str, embed, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        if self.mode == "bm25":
            return self.keyword(question, k, kinds)
        if self.mode == "vector":
            return self.semantic(question, embed, k, kinds)
        pool = max(self.pool, k)
        return rrf([self.semantic(question, embed, pool, kinds), self.keyword(question, pool, kinds)], self.rrf_k)[:k]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load the book's chunks and vectors into a local OpenSearch.")
    ap.add_argument("question", nargs="?", default="how does edit distance work", help="a test question to run afterwards")
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="structure")
    ap.add_argument("--variant", choices=list(VARIANTS), default="plain")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    args = ap.parse_args(argv)

    con = open_db(args.db)
    chunks = load_chunks(con, args.strategy)
    if not chunks:
        print(f"No chunks for {args.strategy!r}. Run: python -m rag.ingest --strategy {args.strategy}")
        return 1
    config = EmbedConfig(**{**VARIANTS[args.variant].__dict__, "model": DEFAULT_MODEL})
    try:
        matrix = VectorIndex.load(con, chunks, config).matrix
        client = connect()
        name = index_name(args.strategy, args.variant)
        count = build_index(client, name, chunks, matrix)
    except LookupError as exc:
        print(exc)
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}\nIs OpenSearch running at {os.environ.get('OPENSEARCH_URL', DEFAULT_URL)}? See the README (R11).")
        return 1
    print(f"indexed {count} chunks into {name!r} ({matrix.shape[1]}-dimension vectors)\n")
    embed = partial(ollama_embed, model=DEFAULT_MODEL)
    index = OpenSearchIndex(client, chunks, config, index=name)
    for mode in MODES:
        index.mode = mode
        print(f"{mode}:")
        for hit in index.ask(args.question, embed, k=3, kinds={"section", "intro"}):
            print(f"  {hit.rank}. {hit.score:.3f}  {hit.chunk.citation}  [{hit.chunk.chunk_id}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
