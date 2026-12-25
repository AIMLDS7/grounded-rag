"""SQLite storage: documents, passages, a full-text index, embeddings and feedback.

One file holds everything, so there is nothing to keep in sync. Embeddings are keyed by
passage hash and model, which means unchanged text is never embedded (or paid for) twice.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .documents import Passage
from .text import STOPWORDS, words

SCHEMA_VERSION = 2
SCHEMA = """
CREATE TABLE documents (
    id          INTEGER PRIMARY KEY,
    path        TEXT NOT NULL UNIQUE,
    fingerprint TEXT NOT NULL,
    pages       INTEGER NOT NULL,
    bytes       INTEGER NOT NULL,
    indexed_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE TABLE chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    page        INTEGER NOT NULL,
    section     TEXT NOT NULL,
    text        TEXT NOT NULL,
    hash        TEXT NOT NULL
);
CREATE INDEX idx_chunks_document ON chunks(document_id);
CREATE INDEX idx_chunks_hash ON chunks(hash);
CREATE TABLE vectors (
    hash  TEXT NOT NULL,
    model TEXT NOT NULL,
    vec   BLOB NOT NULL,
    PRIMARY KEY (hash, model)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    section, text, content='chunks', content_rowid='id',
    tokenize="porter unicode61 remove_diacritics 2"
);
CREATE TRIGGER chunks_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, section, text) VALUES (new.id, new.section, new.text);
END;
CREATE TRIGGER chunks_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, section, text)
    VALUES ('delete', old.id, old.section, old.text);
END;
"""
FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    verdict      TEXT NOT NULL CHECK (verdict IN ('up', 'down')),
    message      TEXT NOT NULL DEFAULT '',
    answer       TEXT NOT NULL DEFAULT '',
    citation_ids TEXT NOT NULL DEFAULT '[]',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@dataclass(frozen=True)
class Chunk:
    id: int
    file: str
    page: int
    section: str
    text: str
    hash: str

    @property
    def indexed_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text


_CHUNK = (
    "SELECT c.id, d.path AS file, c.page, c.section, c.text, c.hash"
    " FROM chunks c JOIN documents d ON d.id = c.document_id"
)


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=15)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            # The index can always be rebuilt from the files, so older layouts are dropped.
            # Feedback can't, so it is kept.
            for table in ("chunks_fts", "chunks", "vectors", "documents", "meta"):
                self._db.execute(f"DROP TABLE IF EXISTS {table}")
            self._db.executescript(SCHEMA)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._db.executescript(FEEDBACK_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _write(self):
        with self._lock, self._db:  # commits, or rolls back on an exception
            yield self._db

    def _read(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    # -- documents ---------------------------------------------------------

    def fingerprints(self) -> dict[str, str]:
        return {r["path"]: r["fingerprint"] for r in self._read("SELECT * FROM documents")}

    def replace_document(
        self, path: str, *, fingerprint: str, pages: int, size: int, passages: list[Passage]
    ) -> None:
        with self._write() as db:
            self._delete(db, path)
            doc_id = db.execute(
                "INSERT INTO documents (path, fingerprint, pages, bytes) VALUES (?, ?, ?, ?)",
                (path, fingerprint, pages, size),
            ).lastrowid
            db.executemany(
                "INSERT INTO chunks (document_id, page, section, text, hash)"
                " VALUES (?, ?, ?, ?, ?)",
                [(doc_id, p.page, p.section, p.text, p.hash) for p in passages],
            )

    def remove_document(self, path: str) -> None:
        with self._write() as db:
            self._delete(db, path)

    @staticmethod
    def _delete(db: sqlite3.Connection, path: str) -> None:
        db.execute(
            "DELETE FROM chunks WHERE document_id IN (SELECT id FROM documents WHERE path = ?)",
            (path,),
        )
        db.execute("DELETE FROM documents WHERE path = ?", (path,))

    def documents(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._read(
                "SELECT d.path AS file, d.pages, d.bytes, d.indexed_at, COUNT(c.id) AS passages"
                " FROM documents d LEFT JOIN chunks c ON c.document_id = d.id"
                " GROUP BY d.id ORDER BY d.path"
            )
        ]

    # -- passages ----------------------------------------------------------

    def chunks(self, ids: Iterable[int] | None = None) -> list[Chunk]:
        if ids is None:
            rows = self._read(f"{_CHUNK} ORDER BY c.id")
        else:
            wanted = list(ids)
            marks = ",".join("?" * len(wanted))
            rows = self._read(f"{_CHUNK} WHERE c.id IN ({marks})", wanted)
        return [Chunk(**dict(r)) for r in rows]

    def keyword_search(self, query: str, limit: int) -> list[int]:
        """Passage ids ranked by BM25. Only passages that share a word are returned."""
        terms = [w for w in words(query) if w not in STOPWORDS] or words(query)
        if not terms:
            return []
        # Terms are bare words, and quoted, so nothing in a question can act as FTS5 syntax.
        match = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms[:64]))
        rows = self._read(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?"
            " ORDER BY bm25(chunks_fts), rowid LIMIT ?",
            (match, limit),
        )
        return [r["rowid"] for r in rows]

    # -- vectors -----------------------------------------------------------

    def missing_vectors(self, model: str) -> list[Chunk]:
        rows = self._read(
            f"{_CHUNK} LEFT JOIN vectors v ON v.hash = c.hash AND v.model = ?"
            " WHERE v.hash IS NULL GROUP BY c.hash ORDER BY c.id",
            (model,),
        )
        return [Chunk(**dict(r)) for r in rows]

    def save_vectors(self, model: str, hashes: list[str], matrix: np.ndarray) -> None:
        rows = [
            (h, model, np.asarray(v, dtype="<f4").tobytes())
            for h, v in zip(hashes, matrix, strict=True)
        ]
        with self._write() as db:
            db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", rows)

    def prune_vectors(self) -> None:
        with self._write() as db:
            db.execute("DELETE FROM vectors WHERE hash NOT IN (SELECT hash FROM chunks)")

    def load_vectors(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        """(passage ids, matrix with one row per id)."""
        rows = self._read(
            "SELECT c.id, v.vec FROM chunks c JOIN vectors v ON v.hash = c.hash"
            " WHERE v.model = ? ORDER BY c.id",
            (model,),
        )
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
        ids = np.array([r["id"] for r in rows], dtype=np.int64)
        matrix = np.frombuffer(b"".join(r["vec"] for r in rows), dtype="<f4")
        return ids, matrix.reshape(len(rows), -1)

    def counts(self) -> dict[str, int]:
        row = self._read(
            "SELECT (SELECT COUNT(*) FROM documents) AS files,"
            " (SELECT COUNT(*) FROM chunks) AS chunks"
        )[0]
        return dict(row)

    # -- feedback ----------------------------------------------------------

    def add_feedback(self, verdict: str, message: str, answer: str, citation_ids: list[int]) -> int:
        with self._write() as db:
            cursor = db.execute(
                "INSERT INTO feedback (verdict, message, answer, citation_ids) VALUES (?, ?, ?, ?)",
                (verdict, message, answer, json.dumps(citation_ids)),
            )
            return int(cursor.lastrowid or 0)

    def feedback(self, verdict: str | None = None) -> list[dict[str, Any]]:
        where, params = ("WHERE verdict = ?", (verdict,)) if verdict else ("", ())
        return [dict(r) for r in self._read(f"SELECT * FROM feedback {where} ORDER BY id", params)]
