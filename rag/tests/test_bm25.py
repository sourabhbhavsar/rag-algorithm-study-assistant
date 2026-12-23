import math

from rag.bm25 import BM25Index, tokenize
from rag.chunk import Chunk


def chunk(cid, text, section="1.1", kind="section"):
    return Chunk(chunk_id=cid, strategy="structure", chapter=1, chapter_title="Recursion", section_id=section,
                 section_title="Mergesort", kind=kind, advanced=False, printed_start=1, printed_end=1, text=text,
                 words=len(text.split()), touches=[section])


def test_tokenize_lowercases_splits_hyphens_and_drops_accents():
    assert tokenize("Bellman-Ford runs in O(V E) time") == ["bellman", "ford", "runs", "in", "o", "v", "e", "time"]
    assert tokenize("Borůvka's and Jarník's") == ["boruvka", "s", "and", "jarnik", "s"]
    assert tokenize("") == []


def test_rare_words_have_a_higher_idf_than_common_ones():
    index = BM25Index([chunk("a", "the dijkstra algorithm"), chunk("b", "the merge algorithm"),
                       chunk("c", "the quick algorithm")])
    assert index.idf["dijkstra"] > index.idf["algorithm"]
    assert math.isclose(index.idf["algorithm"], math.log(1 + 0.5 / 3.5))      # in every passage: close to zero
    assert index.idf["algorithm"] > 0                                          # smoothed: never negative


def test_the_passage_with_the_rare_word_ranks_first():
    index = BM25Index([chunk("a", "sorting sorting sorting an array"), chunk("b", "dijkstra finds paths"),
                       chunk("c", "sorting is common")])
    hits = index.search("dijkstra sorting", k=3)
    assert [h.chunk.chunk_id for h in hits][0] == "b"


def test_repeating_a_word_helps_but_with_diminishing_returns():
    docs = [chunk(str(n), " ".join(["merge"] * n + ["pad"] * (20 - n))) for n in (1, 2, 10, 20)]
    scores = {c.chunk_id: s for c, s in zip(docs, BM25Index(docs).scores("merge"))}
    assert scores["1"] < scores["2"] < scores["10"] < scores["20"]
    first_gain, last_gain = scores["2"] - scores["1"], (scores["20"] - scores["10"]) / 10
    assert first_gain > last_gain                                              # saturation: later mentions add less


def test_a_match_in_a_short_passage_beats_the_same_match_in_a_long_one():
    short = chunk("s", "merge sort")
    long = chunk("l", "merge " + " ".join(f"filler{i}" for i in range(80)))
    assert BM25Index([short, long]).search("merge", k=2)[0].chunk.chunk_id == "s"


def test_passages_sharing_no_word_are_not_results():
    index = BM25Index([chunk("a", "merge sort"), chunk("b", "quick sort")])
    assert index.search("topological ordering") == []
    assert index.search("") == []


def test_exercises_can_be_excluded():
    index = BM25Index([chunk("t", "merge sort explained"), chunk("e", "merge sort merge sort", kind="exercises")])
    assert [h.chunk.chunk_id for h in index.search("merge sort", kinds={"section", "intro"})] == ["t"]


def test_ask_matches_the_vector_index_interface_and_ignores_the_embedder():
    index = BM25Index([chunk("a", "merge sort")])
    hits = index.ask("merge", embed=None, k=3, kinds=None)
    assert hits[0].rank == 1 and hits[0].chunk.chunk_id == "a" and hits[0].score > 0


def test_breadcrumb_option_makes_the_section_title_searchable():
    chunks = [chunk("a", "we split the array in half")]
    assert BM25Index(chunks).search("mergesort") == []
    assert BM25Index(chunks, breadcrumb=True).search("mergesort")[0].chunk.chunk_id == "a"


def test_explain_adds_up_to_the_score():
    index = BM25Index([chunk("a", "dijkstra dijkstra finds shortest paths"), chunk("b", "other text here")])
    rows = index.explain("dijkstra shortest zebra", 0)
    assert [r[0] for r in rows][0] == "dijkstra" and all(r[0] != "zebra" for r in rows)
    assert math.isclose(sum(r[3] for r in rows), index.scores("dijkstra shortest zebra")[0])
