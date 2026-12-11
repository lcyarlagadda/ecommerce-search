"""Keyword retrieval: a field-weighted BM25 (BM25F-style) inverted index."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .models import Product
from .text import correct_token, expand_synonyms, stem, surface_tokens

# A match in the title matters more than one buried in the description.
FIELD_WEIGHTS = {"title": 3.0, "brand": 2.5, "category": 2.0, "tags": 1.5, "description": 1.0}


def _fields(p: Product) -> dict[str, str]:
    return {
        "title": p.title,
        "brand": p.brand,
        "category": p.category,
        "tags": " ".join(p.tags),
        "description": p.description,
    }


class KeywordIndex:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, float]] = defaultdict(dict)  # term -> {doc: weighted tf}
        self.doc_len: list[float] = []
        self.avg_len = 0.0
        self.doc_freq: dict[str, int] = {}
        # Unstemmed words and their frequency, used for spelling correction:
        # "hikng" is 1 edit from "hiking" but 2 from its stem "hik".
        self.surface_freq: Counter[str] = Counter()

    def build(self, products: list[Product]) -> None:
        self.postings.clear()
        self.surface_freq.clear()
        self.doc_len = []
        for doc_id, p in enumerate(products):
            tf: Counter[str] = Counter()
            for field, text in _fields(p).items():
                words = surface_tokens(text)
                self.surface_freq.update(words)
                for tok in map(stem, words):
                    tf[tok] += FIELD_WEIGHTS[field]
            for term, w in tf.items():
                self.postings[term][doc_id] = w
            self.doc_len.append(sum(tf.values()))
        n = len(self.doc_len)
        self.avg_len = (sum(self.doc_len) / n) if n else 0.0
        self.doc_freq = {t: len(d) for t, d in self.postings.items()}

    def idf(self, term: str) -> float:
        n = len(self.doc_len)
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def correct(self, query: str) -> list[str]:
        """Query words with unknown ones spell-corrected (unstemmed, readable)."""
        return [
            w if stem(w) in self.doc_freq else correct_token(w, self.surface_freq)
            for w in surface_tokens(query)
        ]

    def search(self, query: str, candidates: set[int] | None = None) -> list[tuple[int, float]]:
        terms = expand_synonyms([stem(w) for w in self.correct(query)])
        scores: dict[int, float] = defaultdict(float)
        for term, qweight in terms:
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf(term)
            for doc_id, tf in posting.items():
                if candidates is not None and doc_id not in candidates:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avg_len)
                scores[doc_id] += qweight * idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
