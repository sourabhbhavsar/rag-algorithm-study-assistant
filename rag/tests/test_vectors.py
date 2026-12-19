import re
import zlib

import numpy as np
import pytest

from rag.chunk import Chunk
from rag.search import snippet
from rag.store import open_db, sync_chunks
from rag.vectors import (VARIANTS, EmbedConfig, VectorIndex, embed_chunks, ensure_schema, input_hash, normalize_rows)

DIM = 64


class ToyEmbedder:
    """A stand-in model: hashes each word into one of 64 slots, so texts sharing words get similar vectors.
    It also counts calls and returns UN-normalized vectors, like a model that does not normalize."""

    def __init__(self):
        self.texts_seen: list[str] = []

    def __call__(self, texts):
        self.texts_seen.extend(texts)
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % DIM] += 3.0
        return out


def chunk(chunk_id, text, section="1.1", kind="section", title="Title", chapter_title="Chapter"):
    return Chunk(chunk_id=chunk_id, strategy="structure", chapter=1, chapter_title=chapter_title, section_id=section,
                 section_title=title, kind=kind, advanced=False, printed_start=1, printed_end=1, text=text,
                 words=len(text.split()), touches=[section])


CHUNKS = [
    chunk("1.1-001", "edit distance counts insertions deletions and substitutions between two strings", "1.1", title="Edit"),
    chunk("1.2-001", "dijkstra shortest paths use a priority queue and nonnegative edge weights", "1.2", title="Paths"),
    chunk("1.3-001", "huffman codes build an optimal prefix free binary tree greedily", "1.3", title="Huffman"),
    chunk("1.x-001", "exercise prove that edit distance is symmetric", "1.x", kind="exercises", title="Exercises"),
]


@pytest.fixture
def con():
    connection = open_db(":memory:")
    sync_chunks(connection, "structure", CHUNKS)
    return connection


# ---------- what gets embedded ----------

def test_plain_embeds_only_the_text_and_prefix_variants_add_their_prefix():
    c = CHUNKS[0]
    assert VARIANTS["plain"].doc_text(c) == c.text
    assert VARIANTS["prefix"].doc_text(c).startswith("search_document: ")
    assert VARIANTS["prefix"].query_text("hello") == "search_query: hello"


def test_breadcrumb_variant_puts_the_trail_in_front_of_the_text():
    text = VARIANTS["prefix+breadcrumb"].doc_text(CHUNKS[0])
    assert text.startswith("search_document: Chapter > 1.1 Edit\n") and text.endswith(CHUNKS[0].text)


def test_the_hash_depends_on_both_the_model_and_the_exact_text():
    assert input_hash("m1", "a") != input_hash("m2", "a") and input_hash("m1", "a") != input_hash("m1", "b")


# ---------- normalization ----------

def test_rows_are_scaled_to_unit_length_and_original_lengths_are_reported():
    unit, norms = normalize_rows(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.0) and np.allclose(norms, [5.0, 2.0])


def test_a_zero_vector_does_not_cause_a_division_error():
    unit, norms = normalize_rows(np.zeros((1, 3)))
    assert np.all(unit == 0) and norms[0] == 0


# ---------- embedding job ----------

def test_first_run_embeds_everything_and_second_run_embeds_nothing(con):
    embedder = ToyEmbedder()
    first = embed_chunks(con, CHUNKS, VARIANTS["plain"], embedder)
    calls_after_first = len(embedder.texts_seen)
    second = embed_chunks(con, CHUNKS, VARIANTS["plain"], embedder)
    assert (first.embedded, first.reused) == (4, 0) and (second.embedded, second.reused) == (0, 4)
    assert len(embedder.texts_seen) == calls_after_first            # the model was not called at all the second time


def test_only_a_changed_chunk_is_embedded_again(con):
    embedder = ToyEmbedder()
    embed_chunks(con, CHUNKS, VARIANTS["plain"], embedder)
    edited = CHUNKS[:3] + [chunk("1.x-001", "a completely different exercise text", "1.x", kind="exercises")]
    result = embed_chunks(con, edited, VARIANTS["plain"], embedder)
    assert (result.embedded, result.reused) == (1, 3)


def test_each_variant_and_each_model_gets_its_own_vectors(con):
    embedder = ToyEmbedder()
    embed_chunks(con, CHUNKS, VARIANTS["plain"], embedder)
    assert embed_chunks(con, CHUNKS, VARIANTS["prefix"], embedder).embedded == 4
    other_model = EmbedConfig("plain", model="another-model")
    assert embed_chunks(con, CHUNKS, other_model, embedder).embedded == 4


def test_identical_texts_are_embedded_once():
    con = open_db(":memory:")
    twins = [chunk("a", "same words here"), chunk("b", "same words here")]
    sync_chunks(con, "structure", twins)
    assert embed_chunks(con, twins, VARIANTS["plain"], ToyEmbedder()).embedded == 1


def test_stored_vectors_have_unit_length_and_the_models_own_length_is_recorded(con):
    result = embed_chunks(con, CHUNKS, VARIANTS["plain"], ToyEmbedder())
    stored = con.execute("SELECT vector, raw_norm FROM vectors").fetchall()
    assert all(abs(np.linalg.norm(np.frombuffer(r["vector"], dtype=np.float32)) - 1.0) < 1e-5 for r in stored)
    assert result.raw_norm_min > 1.0                               # the toy model does NOT normalize; we detected it


def test_a_wrong_number_of_vectors_from_the_model_is_an_error(con):
    with pytest.raises(RuntimeError):
        embed_chunks(con, CHUNKS, VARIANTS["plain"], lambda texts: np.ones((1, DIM)))


def test_embedding_in_batches_gives_the_same_vectors_as_one_batch(con):
    embed_chunks(con, CHUNKS, VARIANTS["plain"], ToyEmbedder(), batch_size=1)
    a = VectorIndex.load(con, CHUNKS, VARIANTS["plain"]).matrix.copy()
    con2 = open_db(":memory:")
    embed_chunks(con2, CHUNKS, VARIANTS["plain"], ToyEmbedder(), batch_size=100)
    assert np.allclose(a, VectorIndex.load(con2, CHUNKS, VARIANTS["plain"]).matrix)


# ---------- search ----------

@pytest.fixture
def index(con):
    embedder = ToyEmbedder()
    embed_chunks(con, CHUNKS, VARIANTS["plain"], embedder)
    return VectorIndex.load(con, CHUNKS, VARIANTS["plain"]), embedder


def test_the_best_matching_chunk_comes_first(index):
    idx, embedder = index
    hits = idx.ask("how is edit distance computed between strings", embedder, k=3)
    assert hits[0].chunk.chunk_id in {"1.1-001", "1.x-001"} and hits[0].rank == 1
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_a_different_question_finds_a_different_chunk(index):
    idx, embedder = index
    assert idx.ask("shortest paths with a priority queue", embedder, k=1)[0].chunk.section_id == "1.2"
    assert idx.ask("optimal prefix free binary tree", embedder, k=1)[0].chunk.section_id == "1.3"


def test_the_kind_filter_excludes_exercises(index):
    idx, embedder = index
    hits = idx.ask("prove that edit distance is symmetric", embedder, k=4, kinds={"section", "intro"})
    assert hits and all(h.chunk.kind != "exercises" for h in hits)


def test_asking_for_more_results_than_chunks_returns_what_exists(index):
    idx, embedder = index
    assert len(idx.ask("anything", embedder, k=50)) == 4
    assert idx.ask("anything", embedder, k=5, kinds={"nonexistent"}) == []


def test_scores_are_cosine_similarities(index):
    idx, embedder = index
    top = idx.ask(CHUNKS[1].text, embedder, k=1)[0]               # asking with a chunk's own text
    assert top.chunk.chunk_id == "1.2-001" and abs(top.score - 1.0) < 1e-5


def test_a_query_from_a_different_model_is_rejected_by_dimension(index):
    idx, _ = index
    with pytest.raises(ValueError, match="dimensions"):
        idx.search(np.ones(DIM + 3))


def test_loading_without_embedding_first_explains_what_to_run(con):
    with pytest.raises(LookupError, match="rag.vectors"):
        VectorIndex.load(con, CHUNKS, VARIANTS["plain"])


def test_schema_creation_is_repeatable(con):
    ensure_schema(con)
    ensure_schema(con)


def test_snippet_flattens_whitespace_and_truncates_at_a_word():
    assert snippet("a  b\n\nc") == "a b c"
    assert snippet("word " * 100, 20).endswith("...") and len(snippet("word " * 100, 20)) <= 24
