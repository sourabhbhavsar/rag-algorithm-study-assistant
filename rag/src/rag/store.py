"""The chunk store: one SQLite file holding every chunk with its metadata and a hash of its content.

Why a hash? So that ingestion is IDEMPOTENT: running it twice changes nothing, and editing one section re-processes
only that section's chunks. `sync_chunks` compares the chunks we just built with what is stored and applies only the
difference (add, update, remove). R2 will add a vectors table keyed by `content_hash`, so an unchanged chunk keeps
its vector and only changed chunks are embedded again.

Chunk ids are positional ('3.7-002'), which keeps citations readable. Because the structure-aware chunker works one
section at a time, an edit can renumber chunks inside ITS section only; chunks in every other section keep id and hash.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from rag.chunk import Chunk

DEFAULT_DB = Path("data/derived/chunks.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    strategy       TEXT NOT NULL,
    chunk_id       TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    chapter        INTEGER,
    chapter_title  TEXT,
    section_id     TEXT,
    section_title  TEXT,
    kind           TEXT,
    advanced       INTEGER,
    printed_start  INTEGER,
    printed_end    INTEGER,
    words          INTEGER,
    touches        TEXT,
    text           TEXT NOT NULL,
    PRIMARY KEY (strategy, chunk_id)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def open_db(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    """Open (creating if needed) the store. The folder is created too, since data/derived/ is not in Git."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def content_hash(chunk: Chunk) -> str:
    """Fingerprint of everything that affects retrieval or a citation: the text AND where it is cited from."""
    payload = json.dumps([chunk.text, chunk.section_id, chunk.section_title, chunk.kind, chunk.chapter,
                          chunk.printed_start, chunk.printed_end, chunk.touches], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class SyncResult:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    changed_ids: list[str] = field(default_factory=list)       # ids that were added, updated or removed

    @property
    def total_changes(self) -> int:
        return self.added + self.updated + self.removed

    def __str__(self) -> str:
        return (f"added {self.added}, updated {self.updated}, removed {self.removed}, unchanged {self.unchanged}")


def sync_chunks(con: sqlite3.Connection, strategy: str, chunks: list[Chunk]) -> SyncResult:
    """Make the stored chunks of `strategy` exactly equal to `chunks`, touching only rows that differ.

    One transaction: either every change is applied or none is, so an interrupted run cannot leave a half-updated index.
    """
    stored = {row["chunk_id"]: row["content_hash"]
              for row in con.execute("SELECT chunk_id, content_hash FROM chunks WHERE strategy = ?", (strategy,))}
    result = SyncResult()
    seen: set[str] = set()
    with con:                                            # commits on success, rolls back on error
        for chunk in chunks:
            seen.add(chunk.chunk_id)
            digest = content_hash(chunk)
            if stored.get(chunk.chunk_id) == digest:
                result.unchanged += 1
                continue
            con.execute(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (strategy, chunk.chunk_id, digest, chunk.chapter, chunk.chapter_title, chunk.section_id,
                 chunk.section_title, chunk.kind, int(chunk.advanced), chunk.printed_start, chunk.printed_end,
                 chunk.words, json.dumps(chunk.touches), chunk.text))
            result.changed_ids.append(chunk.chunk_id)
            if chunk.chunk_id in stored:
                result.updated += 1
            else:
                result.added += 1
        for stale in set(stored) - seen:                 # chunks that no longer exist after the rebuild
            con.execute("DELETE FROM chunks WHERE strategy = ? AND chunk_id = ?", (strategy, stale))
            result.removed += 1
            result.changed_ids.append(stale)
    return result


def load_chunks(con: sqlite3.Connection, strategy: str) -> list[Chunk]:
    """Read a strategy's chunks back, in id order of insertion (the order they appear in the book)."""
    rows = con.execute("SELECT rowid, * FROM chunks WHERE strategy = ? ORDER BY rowid", (strategy,)).fetchall()
    return [Chunk(chunk_id=r["chunk_id"], strategy=r["strategy"], chapter=r["chapter"], chapter_title=r["chapter_title"],
                  section_id=r["section_id"], section_title=r["section_title"], kind=r["kind"],
                  advanced=bool(r["advanced"]), printed_start=r["printed_start"], printed_end=r["printed_end"],
                  text=r["text"], words=r["words"], touches=json.loads(r["touches"])) for r in rows]


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    with con:
        con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))


def get_meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None
