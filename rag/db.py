"""SQLite persistence layer.

Single source of truth: chunks (with embedded vectors as float32 blobs),
feedback log and small key/value metadata. Vectors are stored inline so a
crash can never desynchronise an external array file from the chunk table.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .chunking import content_hash
from .models import Chunk, ChunkDraft

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    file       TEXT NOT NULL,
    page       INTEGER NOT NULL DEFAULT 1,
    section    TEXT NOT NULL DEFAULT '',
    ord        INTEGER NOT NULL DEFAULT 0,
    text       TEXT NOT NULL,
    n_tokens   INTEGER NOT NULL DEFAULT 0,
    hash       TEXT NOT NULL UNIQUE,
    vec        BLOB,
    embed_model TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file);

CREATE TABLE IF NOT EXISTS feedback (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    verdict      TEXT NOT NULL CHECK (verdict IN ('up', 'down')),
    message      TEXT NOT NULL DEFAULT '',
    answer       TEXT NOT NULL DEFAULT '',
    citation_ids TEXT NOT NULL DEFAULT '[]',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- chunks ----------------------------------------------------------
    def insert_chunks(self, drafts: list[ChunkDraft]) -> list[tuple[ChunkDraft, int]]:
        """Insert new chunks, skipping content duplicates.

        Returns (draft, id) pairs actually inserted, preserving input order.
        """
        inserted: list[tuple[ChunkDraft, int]] = []
        with self._lock:
            for d in drafts:
                try:
                    cur = self._conn.execute(
                        "INSERT INTO chunks (file, page, section, ord, text, n_tokens, hash)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (d.file, d.page, d.section, d.ord, d.text, d.n_tokens, content_hash(d.text)),
                    )
                    inserted.append((d, int(cur.lastrowid)))
                except sqlite3.IntegrityError:
                    continue  # duplicate content — already indexed
            self._conn.commit()
        return inserted

    def pending_vectors(self) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, file, page, section, ord, text, n_tokens FROM chunks"
                " WHERE vec IS NULL ORDER BY id"
            ).fetchall()
        return [Chunk.from_row(r) for r in rows]

    def set_vectors(self, items: list[tuple[int, np.ndarray]], embed_model: str) -> None:
        with self._lock:
            self._conn.executemany(
                "UPDATE chunks SET vec = ?, embed_model = ? WHERE id = ?",
                [(np.asarray(v, dtype=np.float32).tobytes(), embed_model, cid) for cid, v in items],
            )
            self._conn.commit()

    def clear_vectors(self) -> None:
        with self._lock:
            self._conn.execute("UPDATE chunks SET vec = NULL, embed_model = NULL")
            self._conn.commit()

    def load_index(self) -> tuple[list[Chunk], np.ndarray]:
        """Return indexed chunks (id order) and their stacked vector matrix."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, file, page, section, ord, text, n_tokens, vec"
                " FROM chunks WHERE vec IS NOT NULL ORDER BY id"
            ).fetchall()
        chunks = [Chunk.from_row(r) for r in rows]
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        vectors = [np.frombuffer(r["vec"], dtype=np.float32) for r in rows]
        dims = {v.shape[0] for v in vectors}
        if len(dims) != 1:
            raise ValueError(
                f"Inconsistent vector dimensions {sorted(dims)} — run a full re-ingest."
            )
        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        return chunks, matrix

    def get_chunk(self, chunk_id: int) -> Chunk | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, file, page, section, ord, text, n_tokens FROM chunks WHERE id = ?",
                (chunk_id,),
            ).fetchone()
        return Chunk.from_row(row) if row else None

    def counts(self) -> dict[str, int]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
            files = self._conn.execute("SELECT COUNT(DISTINCT file) c FROM chunks").fetchone()["c"]
            indexed = self._conn.execute(
                "SELECT COUNT(*) c FROM chunks WHERE vec IS NOT NULL"
            ).fetchone()["c"]
        return {"chunks": total, "files": files, "indexed": indexed}

    # -- meta / feedback -------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            self._conn.commit()

    def add_feedback(
        self, verdict: str, message: str, answer: str, citation_ids: list[int]
    ) -> int:
        import json

        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO feedback (verdict, message, answer, citation_ids)"
                " VALUES (?, ?, ?, ?)",
                (verdict, message, answer, json.dumps(citation_ids)),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur
