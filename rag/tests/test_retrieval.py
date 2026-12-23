import re
import zlib

import numpy as np
import pytest

from rag.chunk import Chunk
from rag.retrieval import Retriever, build_retriever
from rag.setups import Setup
from rag.store import open_db, sync_chunks
from rag.tracing import Tracer, read_traces
from rag.vectors import VARIANTS, EmbedConfig, embed_chunks

DIM = 32


def toy_embed(texts):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[row, zlib.crc32(word.encode()) % DIM] += 1.0
    return out


def chunk(cid, text, section, kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="Chapter", section_id=section,
                 section_title="Title", kind=kind, advanced=False, printed_start=1, printed_end=1, text=text,
                 words=len(text.split()), touches=[section])


CHUNKS = [chunk("a-001", "mergesort splits an array and merges the halves", "1.1"),
          chunk("b-001", "dijkstra finds shortest paths with a priority queue", "2.1"),
          chunk("c-001", "edit distance compares two strings", "3.1"),
          chunk("x-001", "mergesort exercise: merge two arrays", "1.x", kind="exercises")]


@pytest.fixture
def con():
    connection = open_db(":memory:")
    sync_chunks(connection, "structure", CHUNKS)
    for name in VARIANTS:
        embed_chunks(connection, CHUNKS, EmbedConfig(**{**VARIANTS[name].__dict__, "model": "toy"}), toy_embed)
    return connection


class FakeScorer:
    model_name = "fake-reranker"

    def score(self, question, passages):
        return [float(len(set(question.split()) & set(p.split()))) for p in passages]


def make(con, **fields):
    setup = Setup(name="t", embedding_model="toy", **fields)
    return build_retriever(setup, con, toy_embed, scorers={setup.reranker: FakeScorer()})


@pytest.mark.parametrize("fields", [{"retriever": "vector"}, {"retriever": "bm25"}, {"retriever": "hybrid"},
                                    {"retriever": "rerank"}, {"retriever": "rerank", "first_stage": "hybrid"}])
def test_every_kind_of_setup_builds_and_finds_the_right_passage(con, fields):
    hits = make(con, **fields).retrieve("how does mergesort split an array", k=2)
    assert hits[0].chunk.chunk_id == "a-001"


def test_exercises_are_excluded_by_default_and_included_when_the_setup_says_so(con):
    question = "mergesort merge two arrays exercise"
    assert "x-001" not in [h.chunk.chunk_id for h in make(con, retriever="vector").retrieve(question, k=4)]
    assert "x-001" in [h.chunk.chunk_id for h in make(con, retriever="vector", exercises=True).retrieve(question, k=4)]


def test_k_defaults_to_the_setups_k_and_can_be_overridden(con):
    retriever = make(con, retriever="vector", k=2)
    assert len(retriever.retrieve("mergesort")) == 2
    assert len(retriever.retrieve("mergesort", k=3)) == 3


def test_a_missing_strategy_says_which_command_to_run(con):
    with pytest.raises(LookupError, match="rag.ingest --strategy fixed"):
        build_retriever(Setup(name="t", strategy="fixed", embedding_model="toy"), con, toy_embed)


def test_a_vector_retrieval_traces_the_embedding_inside_the_retrieve_step(tmp_path, con):
    tracer = Tracer(tmp_path / "t.jsonl")
    with tracer.trace():
        make(con, retriever="vector").retrieve("mergesort", tracer=tracer)
    spans = {s["name"]: s for s in read_traces(tmp_path / "t.jsonl")[0]["spans"]}
    assert spans["embed_query"]["parent_id"] == spans["retrieve"]["span_id"]
    assert spans["embed_query"]["attributes"]["dimensions"] == DIM
    assert spans["retrieve"]["attributes"]["method"] == "vector" and spans["retrieve"]["attributes"]["chunk_ids"]


def test_a_reranker_trace_shows_the_candidates_and_what_moved(tmp_path, con):
    tracer = Tracer(tmp_path / "t.jsonl")
    with tracer.trace():
        make(con, retriever="rerank", pool=3, k=2).retrieve("dijkstra priority queue", tracer=tracer)
    spans = {s["name"]: s["attributes"] for s in read_traces(tmp_path / "t.jsonl")[0]["spans"]}
    assert len(spans["first_stage"]["chunk_ids"]) == 3
    assert spans["rerank"]["model"] == "fake-reranker"
    assert sorted(spans["rerank"]["from_rank"]) == [1, 2, 3]            # a permutation of the first-stage ranks
    assert len(spans["retrieve"]["chunk_ids"]) == 2                     # only k are returned


def test_bm25_needs_no_embedding_and_leaves_no_embed_step(tmp_path, con):
    tracer = Tracer(tmp_path / "t.jsonl")
    with tracer.trace():
        make(con, retriever="bm25").retrieve("mergesort", tracer=tracer)
    assert [s["name"] for s in read_traces(tmp_path / "t.jsonl")[0]["spans"]] == ["retrieve"]
