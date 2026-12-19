import copy

import pytest

from rag.chunk import Chunk, structure_chunks
from rag.show import describe, select, stats_table
from rag.store import content_hash, get_meta, load_chunks, open_db, set_meta, sync_chunks
from rag.structure import Line, Outline, Section


def make_chunk(chunk_id="1.1-001", text="alpha beta gamma", section="1.1", **over):
    base = dict(chunk_id=chunk_id, strategy="structure", chapter=1, chapter_title="Intro", section_id=section,
                section_title="Title", kind="section", advanced=False, printed_start=3, printed_end=4, text=text,
                words=len(text.split()), touches=[section])
    base.update(over)
    return Chunk(**base)


@pytest.fixture
def con():
    return open_db(":memory:")


# ---------- sync ----------

def test_first_sync_adds_everything(con):
    result = sync_chunks(con, "structure", [make_chunk("1.1-001"), make_chunk("1.1-002", "other text")])
    assert (result.added, result.updated, result.removed, result.unchanged) == (2, 0, 0, 0)


def test_syncing_the_same_chunks_again_changes_nothing(con):
    chunks = [make_chunk("1.1-001"), make_chunk("1.1-002", "other text")]
    sync_chunks(con, "structure", chunks)
    again = sync_chunks(con, "structure", chunks)
    assert (again.added, again.updated, again.removed, again.unchanged) == (0, 0, 0, 2)
    assert again.total_changes == 0 and again.changed_ids == []


def test_an_edited_chunk_is_updated_and_the_rest_are_left_alone(con):
    sync_chunks(con, "structure", [make_chunk("1.1-001"), make_chunk("1.1-002", "other text")])
    result = sync_chunks(con, "structure", [make_chunk("1.1-001"), make_chunk("1.1-002", "other text, edited")])
    assert (result.updated, result.unchanged) == (1, 1) and result.changed_ids == ["1.1-002"]
    assert [c.text for c in load_chunks(con, "structure")][1] == "other text, edited"


def test_chunks_that_disappear_are_removed(con):
    sync_chunks(con, "structure", [make_chunk("1.1-001"), make_chunk("1.1-002", "x y")])
    result = sync_chunks(con, "structure", [make_chunk("1.1-001")])
    assert result.removed == 1 and [c.chunk_id for c in load_chunks(con, "structure")] == ["1.1-001"]


def test_a_changed_citation_counts_as_a_change_even_if_the_text_is_identical():
    a, b = make_chunk(), make_chunk(printed_start=9, printed_end=9)
    assert content_hash(a) != content_hash(b)


def test_strategies_are_stored_separately(con):
    sync_chunks(con, "structure", [make_chunk("1.1-001")])
    sync_chunks(con, "fixed", [make_chunk("fixed-0001", strategy="fixed")])
    assert len(load_chunks(con, "structure")) == 1 and len(load_chunks(con, "fixed")) == 1
    sync_chunks(con, "fixed", [])                                  # clearing one strategy must not touch the other
    assert len(load_chunks(con, "structure")) == 1


def test_a_failed_sync_rolls_back_completely(con):
    sync_chunks(con, "structure", [make_chunk("1.1-001")])
    broken = copy.deepcopy(make_chunk("1.1-002", "new"))
    broken.text = None                                              # violates NOT NULL on the second row
    with pytest.raises(Exception):
        sync_chunks(con, "structure", [make_chunk("1.1-001", "changed text"), broken])
    assert [c.text for c in load_chunks(con, "structure")] == ["alpha beta gamma"]


def test_chunks_round_trip_through_the_store(con):
    original = make_chunk(advanced=True, touches=["1.1", "1.2"])
    sync_chunks(con, "structure", [original])
    assert load_chunks(con, "structure") == [original]


def test_meta_values_are_stored_and_replaced(con):
    set_meta(con, "k", "v1")
    set_meta(con, "k", "v2")
    assert get_meta(con, "k") == "v2" and get_meta(con, "missing") is None


# ---------- the claim that matters: an edit only disturbs its own section ----------

def two_section_outline(edit_second=False):
    a = [f"Section A paragraph {i}. " + "alpha " * 70 for i in range(5)]
    b = [f"Section B paragraph {i}. " + "beta " * 70 + ("EDITED" if edit_second and i == 2 else "") for i in range(5)]
    texts = ["1.1   Section A"] + sum([[p, ""] for p in a], []) + ["1.2   Section B"] + sum([[p, ""] for p in b], [])
    lines = [Line(t, 2 + n // 10, 1 + n // 10) for n, t in enumerate(texts)]
    split = 1 + 10
    sections = [Section("1.1", "Section A", "section", 1, "Intro", 0, split),
                Section("1.2", "Section B", "section", 1, "Intro", split, len(lines))]
    return Outline(lines=lines, sections=sections)


def test_editing_one_section_only_changes_that_sections_chunks(con):
    sync_chunks(con, "structure", structure_chunks(two_section_outline(), max_words=200, min_words=60, overlap_words=0))
    result = sync_chunks(con, "structure",
                         structure_chunks(two_section_outline(edit_second=True), max_words=200, min_words=60, overlap_words=0))
    assert result.total_changes >= 1 and result.unchanged >= 1
    assert all(cid.startswith("1.2-") for cid in result.changed_ids)      # section 1.1 was not touched


# ---------- inspector helpers ----------

def test_select_by_id_section_grep_and_sample():
    chunks = [make_chunk("1.1-001", "edit distance is here"), make_chunk("1.2-001", "other topic", section="1.2"),
              make_chunk("1.2-002", "another about Edit Distance", section="1.2")]
    assert [c.chunk_id for c in select(chunks, chunk_id="1.2-001")] == ["1.2-001"]
    assert [c.chunk_id for c in select(chunks, section="1.2")] == ["1.2-001", "1.2-002"]
    assert [c.chunk_id for c in select(chunks, grep="edit distance")] == ["1.1-001", "1.2-002"]
    assert select(chunks, sample=2, seed=1) == select(chunks, sample=2, seed=1)       # same seed, same sample
    assert select(chunks) == []


def test_describe_and_stats_show_the_citation_and_totals():
    chunks = [make_chunk(), make_chunk("2-001", "x", kind="exercises", section="2.x", chapter=2)]
    assert "Chapter 1, Section 1.1" in describe(chunks[0])
    assert "total" in stats_table(chunks) and "exercises" in stats_table(chunks)
