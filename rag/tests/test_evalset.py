import sqlite3

from rag.evalset import Question, load_questions, validate


def make_db():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE chunks (strategy TEXT, chunk_id TEXT, section_id TEXT, text TEXT)")
    con.executemany("INSERT INTO chunks VALUES ('structure', ?, ?, ?)", [
        ("1-001", "1.1", "A reduction turns one problem  into another."),
        ("2-001", "2.1", "Mergesort splits the array."),
    ])
    return con


def test_labels_that_match_the_text_pass():
    qs = [Question("a", "definition", "?", ("1.1",), evidence="Reduction"),
          Question("b", "not_covered", "?", (), absent=("hash table",))]
    assert validate(qs, make_db()) == []


def test_bad_labels_are_reported():
    qs = [Question("a", "definition", "?", ("1.1",), evidence="mergesort"),
          Question("b", "definition", "?", ("9.9",), evidence="x"),
          Question("c", "not_covered", "?", (), absent=("mergesort",))]
    problems = validate(qs, make_db())
    assert len(problems) == 3


def test_shipped_question_file_is_well_formed():
    qs = load_questions()
    assert len(qs) >= 40
    assert any(not q.covered for q in qs) and any(q.covered for q in qs)
