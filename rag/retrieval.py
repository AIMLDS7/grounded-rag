"""Hybrid retrieval: BM25 + dense cosine, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Plus

from .embed import Embedder
from .models import Chunk, Hit

_TOKEN_RE = re.compile(r"[a-z0-9äöüß]{2,}")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion over 0-based index rankings (best first)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class HybridIndex:
    """In-memory search over all indexed chunks.

    Both rankings are computed over the same id-ordered corpus; results are
    fused with RRF, which is scale-free and needs no score calibration.
    """

    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, embedder: Embedder) -> None:
        if len(chunks) != matrix.shape[0]:
            raise ValueError(
                f"Index misaligned: {len(chunks)} chunks vs {matrix.shape[0]} vectors"
            )
        self.chunks = chunks
        self.matrix = matrix
        self.embedder = embedder
        self._corpus_tokens = [tokenize(c.text) for c in chunks]
        # BM25Plus keeps term weights non-negative even on tiny corpora, where
        # the classic BM25 idf estimate goes negative and ranking becomes noise.
        self.bm25 = BM25Plus(self._corpus_tokens) if chunks else None

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        if not self.chunks or self.bm25 is None:
            return []

        q_tokens = tokenize(query)
        bm25_scores = np.asarray(
            self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks)),
            dtype=np.float64,
        )
        bm25_scores = np.clip(bm25_scores, 0.0, None)
        query_vec = self.embedder.embed([query])[0]
        vec_scores = np.asarray(self.matrix @ query_vec, dtype=np.float64)

        bm25_order = _order(bm25_scores)
        vec_order = _order(vec_scores)
        fused = rrf([bm25_order, vec_order])

        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        hits: list[Hit] = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            chunk = self.chunks[idx]
            hits.append(
                Hit(
                    chunk_id=chunk.id,
                    file=chunk.file,
                    page=chunk.page,
                    section=chunk.section,
                    text=chunk.text,
                    score=float(score),
                    bm25=float(bm25_scores[idx]),
                    vec=float(vec_scores[idx]),
                    rank=rank,
                )
            )
        return hits


def _order(scores: np.ndarray) -> list[int]:
    """Descending ranking; ties broken by corpus position for determinism."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))
