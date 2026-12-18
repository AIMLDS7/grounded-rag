"""Embedding providers: OpenAI in production, deterministic hashing offline."""

from __future__ import annotations

import hashlib
import logging
import os
import re

import numpy as np

log = logging.getLogger(__name__)

_MOCK_DIM = 512
_BATCH = 100
_WORD_RE = re.compile(r"[a-z0-9äöüß]{3,}")


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder:
    """Interface: embed texts into a row-normalised float32 matrix."""

    name: str = "base"

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str, api_key: str, base_url: str | None = None) -> None:
        from openai import OpenAI

        self.model = model
        self.name = f"openai:{model}"
        self._client = OpenAI(api_key=api_key, base_url=base_url or None)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH):
            batch = texts[start : start + _BATCH]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            # API returns data ordered by index; be defensive anyway.
            data = sorted(resp.data, key=lambda d: d.index)
            vectors.extend(d.embedding for d in data)
        return _normalize(np.vstack(vectors))


class MockEmbedder(Embedder):
    """Feature-hashing embedder: deterministic, offline, no dependencies.

    Shared words/bigrams land on the same signed bins, so overlapping texts
    produce positive cosine similarity — enough for retrieval smoke tests.
    """

    name = "mock:hash-512"

    @property
    def dim(self) -> int:
        return _MOCK_DIM

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(_MOCK_DIM, dtype=np.float32)
        words = _WORD_RE.findall(text.lower())
        for word in words:
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            sign = 1.0 if (h >> 9) & 1 else -1.0
            vec[h % _MOCK_DIM] += sign
        for a, b in zip(words, words[1:]):
            h = int(hashlib.md5(f"{a}_{b}".encode("utf-8")).hexdigest(), 16)
            sign = 1.0 if (h >> 9) & 1 else -1.0
            vec[h % _MOCK_DIM] += 2.5 * sign
        if not words:
            vec[0] = 1.0
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(np.vstack([self._one(t) for t in texts]))


def make_embedder(mock: bool, model: str, api_key: str | None, base_url: str | None) -> Embedder:
    if mock:
        log.info("Embedder: mock (offline mode)")
        return MockEmbedder()
    assert api_key, "api_key required for non-mock embedder"
    log.info("Embedder: OpenAI %s", model)
    return OpenAIEmbedder(model=model, api_key=api_key, base_url=base_url)


def openai_base_url() -> str | None:
    return os.environ.get("OPENAI_BASE_URL") or None
