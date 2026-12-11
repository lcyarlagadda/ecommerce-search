"""Semantic retrieval: dense vectors + exact cosine search.

Exact search over a numpy matrix is fine up to ~1M products. Beyond that,
swap this class for an ANN index (FAISS HNSW, pgvector, OpenSearch k-NN)
behind the same `build` / `search` interface.
"""
from __future__ import annotations

import numpy as np

from .embeddings import Embedder
from .models import Product


def product_text(p: Product) -> str:
    return f"{p.title}. {p.brand} {p.category}. {' '.join(p.tags)}. {p.description}"


class SemanticIndex:
    def __init__(self, embedder: Embedder, min_similarity: float = 0.2) -> None:
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.matrix = np.zeros((0, embedder.dim), dtype=np.float32)

    def build(self, products: list[Product]) -> None:
        self.matrix = self.embedder.embed([product_text(p) for p in products])

    def search(
        self, query: str, candidates: set[int] | None = None, top_k: int = 200
    ) -> list[tuple[int, float]]:
        if len(self.matrix) == 0:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.matrix @ q
        if candidates is not None:
            mask = np.full(len(sims), -np.inf, dtype=np.float32)
            idx = np.fromiter(candidates, dtype=np.int64)
            mask[idx] = sims[idx]
            sims = mask
        k = min(top_k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(i), float(sims[i])) for i in top if sims[i] >= self.min_similarity]
