"""Embedding backends. The engine only depends on the `Embedder` protocol."""
from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 matrix of L2-normalised vectors."""
        ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class SentenceTransformerEmbedder:
    """Real semantic embeddings (default: all-MiniLM-L6-v2, 384 dims)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=64, show_progress_bar=False)
        return _normalise(np.asarray(vecs))


class HashingEmbedder:
    """Dependency-free fallback that hashes words and character trigrams.

    It captures lexical overlap and spelling similarity, not meaning. Use it
    for tests and offline development; use SentenceTransformerEmbedder in
    production.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.md5(feature.encode()).digest()[:8], "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                idx, sign = self._bucket("w:" + tok)
                m[i, idx] += 2.0 * sign
                padded = f"#{tok}#"
                for j in range(len(padded) - 2):
                    idx, sign = self._bucket("c:" + padded[j : j + 3])
                    m[i, idx] += sign
        return _normalise(m)


def default_embedder() -> Embedder:
    try:
        return SentenceTransformerEmbedder()
    except Exception:  # package missing or model download failed
        return HashingEmbedder()
