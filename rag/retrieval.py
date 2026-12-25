"""Hybrid search: BM25 from SQLite plus cosine similarity, merged by rank."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from .embed import Embedder
from .store import Chunk, Store

log = logging.getLogger(__name__)

RRF_K = 60
POOL = 30  # candidates taken from each ranking before merging


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    rank: int  # 1-based, and the number used in [n] citations
    score: float
    keyword_rank: int | None
    vector_rank: int | None

    def to_public(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "id": self.chunk.id,
            "file": self.chunk.file,
            "page": self.chunk.page,
            "section": self.chunk.section,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "keyword_rank": self.keyword_rank,
            "vector_rank": self.vector_rank,
        }


def fuse(*rankings: list[int], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Ranks are comparable across methods; raw scores are not."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridSearch:
    """A read-only snapshot of the vectors. Indexing builds a new one and swaps it in."""

    def __init__(self, store: Store, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self.ids, self.matrix = store.load_vectors(embedder.name)

    def search(self, query: str, top_k: int) -> list[Hit]:
        keyword = self.store.keyword_search(query, POOL)
        vector = self._vector_search(query)
        fused = fuse(keyword, vector)

        found = {c.id: c for c in self.store.chunks([i for i, _ in fused])}
        hits: list[Hit] = []
        seen: set[str] = set()
        for chunk_id, score in fused:
            chunk = found.get(chunk_id)  # missing if it was re-indexed a moment ago
            if chunk is None or chunk.hash in seen:
                continue
            seen.add(chunk.hash)
            hits.append(
                Hit(
                    chunk=chunk,
                    rank=len(hits) + 1,
                    score=score,
                    keyword_rank=_rank(keyword, chunk_id),
                    vector_rank=_rank(vector, chunk_id),
                )
            )
            if len(hits) == top_k:
                break
        return hits

    def _vector_search(self, query: str) -> list[int]:
        if not len(self.ids):
            return []
        try:
            vector = self.embedder.embed([query])[0]
        except Exception:
            log.exception("Embedding the question failed; using keyword search only")
            return []
        scores = self.matrix @ vector
        best = np.argsort(-scores, kind="stable")[:POOL]
        return [int(self.ids[i]) for i in best if scores[i] > self.embedder.min_score]


def _rank(ranking: list[int], item: int) -> int | None:
    return ranking.index(item) + 1 if item in ranking else None
