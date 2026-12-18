"""Shared domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChunkDraft:
    """A chunk parsed from a source file, before persistence."""

    file: str
    page: int
    section: str
    ord: int
    text: str
    n_tokens: int


@dataclass(frozen=True)
class Chunk:
    """A persisted, indexed chunk."""

    id: int
    file: str
    page: int
    section: str
    ord: int
    text: str
    n_tokens: int

    @classmethod
    def from_row(cls, row: Any) -> "Chunk":
        return cls(
            id=row["id"],
            file=row["file"],
            page=row["page"],
            section=row["section"],
            ord=row["ord"],
            text=row["text"],
            n_tokens=row["n_tokens"],
        )


@dataclass(frozen=True)
class Hit:
    """One retrieval result presented to the prompt and the UI."""

    chunk_id: int
    file: str
    page: int
    section: str
    text: str
    score: float
    bm25: float
    vec: float
    rank: int  # 1-based position in the context

    def snippet(self, length: int = 260) -> str:
        flat = " ".join(self.text.split())
        return flat if len(flat) <= length else flat[: length - 1].rstrip() + "…"

    def to_public(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "id": self.chunk_id,
            "file": self.file,
            "page": self.page,
            "section": self.section,
            "score": round(self.score, 4),
            "bm25": round(self.bm25, 4),
            "vec": round(self.vec, 4),
            "snippet": self.snippet(),
        }


@dataclass
class IngestReport:
    """Outcome of an ingest run."""

    files_scanned: int = 0
    files_ingested: int = 0
    chunks_added: int = 0
    chunks_skipped_duplicate: int = 0
    total_chunks: int = 0
    index_size: int = 0
    duration_ms: int = 0
    errors: list[str] = field(default_factory=list)

    def to_public(self) -> dict[str, Any]:
        return {
            "files_scanned": self.files_scanned,
            "files_ingested": self.files_ingested,
            "chunks_added": self.chunks_added,
            "chunks_skipped_duplicate": self.chunks_skipped_duplicate,
            "total_chunks": self.total_chunks,
            "index_size": self.index_size,
            "duration_ms": self.duration_ms,
            "errors": self.errors,
        }
