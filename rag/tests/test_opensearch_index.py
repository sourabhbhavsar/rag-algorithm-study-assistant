import numpy as np
import pytest

from rag.chunk import Chunk
from rag.opensearch_index import MODES, OpenSearchIndex, build_index, index_name, mapping
from rag.vectors import VARIANTS


def chunk(cid, kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="C", section_id="1.1", section_title="T",
                 kind=kind, advanced=False, printed_start=1, printed_end=1, text=f"text {cid}", words=2, touches=["1.1"])


class FakeIndices:
    def __init__(self, existing=()):
        self.existing, self.created, self.deleted = set(existing), [], []

    def exists(self, index):
        return index in self.existing

    def delete(self, index):
        self.existing.discard(index)
        self.deleted.append(index)

    def create(self, index, body):
        self.existing.add(index)
        self.created.append((index, body))


class FakeClient:
    """Answers every search with the ids it was told to, and records the queries it received."""

    def __init__(self, keyword_ids=(), vector_ids=(), existing=("idx",), bulk_errors=False):
        self.indices = FakeIndices(existing)
        self.keyword_ids, self.vector_ids, self.bulk_errors = keyword_ids, vector_ids, bulk_errors
        self.searches, self.bulks = [], []

    def search(self, index, body):
        self.searches.append(body)
        ids = self.vector_ids if "knn" in body["query"] else self.keyword_ids
        return {"hits": {"hits": [{"_id": i, "_score": 1.0 / n} for n, i in enumerate(ids, start=1)]}}

    def bulk(self, body, refresh=False):
        self.bulks.append(body)
        items = [{"index": {"_id": line["index"]["_id"], **({"error": "boom"} if self.bulk_errors else {})}}
                 for line in body[::2]]
        return {"errors": self.bulk_errors, "items": items}


CHUNKS = [chunk(c) for c in "abcdef"]
CONFIG = VARIANTS["plain"]


def embed(texts):
    return [[3.0, 4.0] for _ in texts]


def make(client, mode="hybrid", **kw):
    return OpenSearchIndex(client, CHUNKS, CONFIG, mode=mode, index="idx", **kw)


def test_index_names_are_lowercase_and_safe():
    assert index_name("structure", "plain") == "book-structure-plain"
    assert index_name("structure", "prefix+breadcrumb") == "book-structure-prefix-breadcrumb"


def test_mapping_declares_the_vector_field_with_the_right_size():
    m = mapping(768)
    assert m["mappings"]["properties"]["embedding"]["dimension"] == 768
    assert m["mappings"]["properties"]["embedding"]["method"]["name"] == "hnsw"
    assert m["settings"]["index"]["knn"] is True


def test_bm25_mode_runs_only_the_keyword_query_and_maps_ids_to_chunks():
    client = FakeClient(keyword_ids=["c", "a"])
    hits = make(client, "bm25").ask("q", embed, k=5, kinds={"section"})
    assert [h.chunk.chunk_id for h in hits] == ["c", "a"] and [h.rank for h in hits] == [1, 2]
    assert len(client.searches) == 1 and "bool" in client.searches[0]["query"]
    assert client.searches[0]["query"]["bool"]["filter"] == [{"terms": {"kind": ["section"]}}]


def test_vector_mode_sends_a_unit_vector_and_filters_inside_the_knn_clause():
    client = FakeClient(vector_ids=["b"])
    hits = make(client, "vector").ask("q", embed, k=3, kinds={"section", "intro"})
    knn = client.searches[0]["query"]["knn"]["embedding"]
    assert [h.chunk.chunk_id for h in hits] == ["b"]
    assert knn["vector"] == pytest.approx([0.6, 0.8]) and knn["k"] == 3
    assert knn["filter"]["bool"]["filter"] == [{"terms": {"kind": ["intro", "section"]}}]


def test_no_kinds_means_no_filter():
    client = FakeClient(keyword_ids=["a"], vector_ids=["a"])
    make(client, "bm25").ask("q", embed, kinds=None)
    make(client, "vector").ask("q", embed, kinds=None)
    assert client.searches[0]["query"]["bool"]["filter"] == []
    assert "filter" not in client.searches[1]["query"]["knn"]["embedding"]


def test_hybrid_merges_both_rankings_with_rrf():
    client = FakeClient(keyword_ids=["a", "b", "c"], vector_ids=["c", "b", "d"])
    hits = make(client, "hybrid").ask("q", embed, k=4)
    assert {h.chunk.chunk_id for h in hits[:2]} == {"b", "c"}          # found by both
    assert len(client.searches) == 2


def test_hybrid_takes_a_pool_at_least_as_big_as_k():
    client = FakeClient(keyword_ids=["a"], vector_ids=["a"])
    make(client, "hybrid", pool=2).ask("q", embed, k=5)
    assert all(s["size"] == 5 for s in client.searches)


def test_unknown_ids_from_the_server_are_ignored():
    client = FakeClient(keyword_ids=["zzz", "a"])
    hits = make(client, "bm25").ask("q", embed)
    assert [h.chunk.chunk_id for h in hits] == ["a"]


def test_a_missing_index_says_how_to_build_it():
    with pytest.raises(LookupError, match="rag.opensearch_index"):
        make(FakeClient(existing=()))


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        make(FakeClient(), "fuzzy")
    assert MODES == ("bm25", "vector", "hybrid")


def test_build_index_recreates_the_index_and_loads_every_chunk_with_its_vector():
    client = FakeClient(existing=("idx",))
    matrix = np.eye(6, 4, dtype=np.float32)
    assert build_index(client, "idx", CHUNKS, matrix) == 6
    assert client.indices.deleted == ["idx"] and client.indices.created[0][0] == "idx"
    assert client.indices.created[0][1]["mappings"]["properties"]["embedding"]["dimension"] == 4
    lines = client.bulks[0]
    assert len(lines) == 12 and lines[1]["chunk_id"] == "a" and lines[1]["embedding"] == [1.0, 0.0, 0.0, 0.0]
    assert "C" in lines[1]["content"] and "text a" in lines[1]["content"]       # breadcrumb + text


def test_build_index_reports_failed_documents():
    with pytest.raises(RuntimeError, match="failed to index"):
        build_index(FakeClient(bulk_errors=True), "idx", CHUNKS, np.eye(6, 4, dtype=np.float32))
