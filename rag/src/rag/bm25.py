"""BM25: keyword search written by hand.

A passage scores higher the more of the question's words it contains, with three adjustments:
  rarity       a rare word ("Dijkstra") counts for more than a common one ("the")           -> IDF
  saturation   the 10th mention of a word adds much less than the 1st                       -> k1
  length       a match in a short passage counts for more than in a long one                -> b

    score(passage) = sum over question words w of   IDF(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))

where tf is how often w occurs in the passage and len is the passage's word count. IDF is the smoothed form used by
Lucene, Elasticsearch and OpenSearch: ln(1 + (N - n + 0.5) / (n + 0.5)), with N passages and n containing the word.

There is no model and no training: it is counting. The index is built in memory from the stored chunks in a few
milliseconds, so there is nothing to keep in sync.

    python -m rag.bm25 "Bellman-Ford running time"
    python -m rag.bm25 "Bellman-Ford running time" --explain      # which words produced the top score
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

from rag.chunk import STRATEGIES, Chunk
from rag.search import snippet
from rag.store import DEFAULT_DB, load_chunks, open_db
from rag.vectors import Hit

TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, with accents removed so 'Borůvka' matches 'Boruvka'. 'Bellman-Ford' is two words."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return TOKEN.findall(plain)


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, breadcrumb: bool = False):
        self.chunks, self.k1, self.b, self.breadcrumb = chunks, k1, b, breadcrumb
        documents = [tokenize(self.document_text(c)) for c in chunks]
        self.lengths = np.array([len(d) for d in documents], dtype=np.float64)
        self.avg_length = float(self.lengths.mean()) if len(documents) else 0.0
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, words in enumerate(documents):
            for word, tf in Counter(words).items():
                docs, tfs = postings.setdefault(word, ([], []))
                docs.append(i)
                tfs.append(tf)
        n_docs = len(documents)
        self.postings = {w: (np.array(d), np.array(t, dtype=np.float64)) for w, (d, t) in postings.items()}
        self.idf = {w: math.log(1 + (n_docs - len(d) + 0.5) / (len(d) + 0.5)) for w, (d, _) in self.postings.items()}

    def document_text(self, chunk: Chunk) -> str:
        return f"{chunk.breadcrumb}\n{chunk.text}" if self.breadcrumb else chunk.text

    def contribution(self, word: str, doc_ids: np.ndarray, tfs: np.ndarray) -> np.ndarray:
        """What one question word adds to the score of each passage that contains it."""
        norm = self.k1 * (1 - self.b + self.b * self.lengths[doc_ids] / self.avg_length)
        return self.idf[word] * tfs * (self.k1 + 1) / (tfs + norm)

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(len(self.chunks))
        for word in tokenize(query):
            if word in self.postings:
                doc_ids, tfs = self.postings[word]
                total[doc_ids] += self.contribution(word, doc_ids, tfs)
        return total

    def search(self, query: str, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        """Top-k passages with a score above zero (a passage sharing no word with the question is not a result)."""
        scores = self.scores(query)
        if kinds is not None:
            scores = np.where(np.array([c.kind in kinds for c in self.chunks]), scores, 0.0)
        order = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:k]
        return [Hit(rank=r, score=float(scores[i]), chunk=self.chunks[i]) for r, i in enumerate(order, start=1)]

    def ask(self, question: str, embed=None, k: int = 5, kinds: set[str] | None = None) -> list[Hit]:
        """Same call as VectorIndex.ask, so the two can be swapped. `embed` is unused: BM25 needs no model."""
        return self.search(question, k=k, kinds=kinds)

    def explain(self, query: str, chunk_index: int) -> list[tuple[str, float, int, float]]:
        """For one passage: (word, idf, times it occurs, points it contributed), biggest first."""
        rows = []
        for word in dict.fromkeys(tokenize(query)):
            if word in self.postings:
                doc_ids, tfs = self.postings[word]
                where = np.nonzero(doc_ids == chunk_index)[0]
                if len(where):
                    j = where[0]
                    points = float(self.contribution(word, doc_ids[j:j + 1], tfs[j:j + 1])[0])
                    rows.append((word, self.idf[word], int(tfs[j]), points))
        return sorted(rows, key=lambda r: -r[3])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Keyword (BM25) search over the book.")
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="structure")
    ap.add_argument("--no-exercises", action="store_true")
    ap.add_argument("--breadcrumb", action="store_true", help="also index each chunk's 'Chapter > Section' header")
    ap.add_argument("--explain", action="store_true", help="show which question words gave the top result its score")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    args = ap.parse_args(argv)

    chunks = load_chunks(open_db(args.db), args.strategy)
    if not chunks:
        print(f"No chunks for {args.strategy!r}. Run: python -m rag.ingest --strategy {args.strategy}")
        return 1
    index = BM25Index(chunks, breadcrumb=args.breadcrumb)
    hits = index.search(args.question, k=args.k, kinds={"section", "intro"} if args.no_exercises else None)
    print(f"bm25/{args.strategy}, top {len(hits)} for: {args.question!r}   words: {tokenize(args.question)}\n")
    for hit in hits:
        c = hit.chunk
        print(f"{hit.rank}. {hit.score:6.2f}  {c.citation}  [{c.chunk_id}, {c.kind}]\n   {c.breadcrumb}\n   {snippet(c.text)}\n")
    if not hits:
        print("no passage contains any word of the question")
    elif args.explain:
        top = chunks.index(hits[0].chunk)
        print(f"why {hits[0].chunk.chunk_id} scored {hits[0].score:.2f}:")
        print(f"  {'word':<14}{'idf':>7}{'count':>7}{'points':>9}")
        for word, idf, tf, points in index.explain(args.question, top):
            print(f"  {word:<14}{idf:>7.2f}{tf:>7}{points:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
