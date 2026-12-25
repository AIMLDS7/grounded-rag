"""Embeddings: an OpenAI-compatible API, or a small offline stand-in."""

from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from .config import Settings
from .text import content_words

BATCH = 100


class Embedder(Protocol):
    name: str
    min_score: float  # cosine below this is noise and is ignored in search

    def embed(self, texts: list[str]) -> np.ndarray: ...


class OpenAIEmbedder:
    min_score = 0.0

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self.model = settings.embed_model
        self.name = f"openai:{settings.embed_model}"
        self._client = OpenAI(api_key=settings.key, base_url=settings.base_url, timeout=60)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            response = self._client.embeddings.create(
                model=self.model, input=texts[start : start + BATCH]
            )
            vectors.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
        return _unit(np.array(vectors, dtype=np.float32))


class OfflineEmbedder:
    """Hashes 3-letter and 4-letter pieces of words into a fixed vector.

    It knows nothing about meaning. It does catch typos and word forms that exact keyword
    search misses, and it needs no network.
    """

    name = "offline:char-ngrams-1024"
    min_score = 0.15
    dim = 1024

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in zip(matrix, texts, strict=True):
            for word in content_words(text):
                padded = f"<{word}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        digest = zlib.crc32(padded[i : i + n].encode())
                        row[digest % self.dim] += 1.0 if digest & (1 << 20) else -1.0
        return _unit(np.sign(matrix) * np.sqrt(np.abs(matrix)))


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def make_embedder(settings: Settings) -> Embedder:
    return OfflineEmbedder() if settings.offline else OpenAIEmbedder(settings)
