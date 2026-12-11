"""Search engine: filtering, retrieval, hybrid fusion and facets."""
from __future__ import annotations

from collections import Counter

from .embeddings import Embedder, default_embedder
from .keyword import KeywordIndex
from .models import Filters, Hit, Product, SearchMode, SearchRequest, SearchResponse
from .semantic import SemanticIndex
from .text import surface_tokens

RRF_K = 60  # standard Reciprocal Rank Fusion constant


def reciprocal_rank_fusion(
    keyword: list[tuple[int, float]],
    semantic: list[tuple[int, float]],
    semantic_weight: float,
) -> list[tuple[int, float, int | None, int | None]]:
    """Fuse two ranked lists by rank, not raw score.

    BM25 scores are unbounded and cosine similarities sit in [-1, 1], so
    adding them directly is meaningless. RRF only uses each document's
    position in each list, which makes the two comparable.
    """
    kw_rank = {doc: r for r, (doc, _) in enumerate(keyword, 1)}
    sem_rank = {doc: r for r, (doc, _) in enumerate(semantic, 1)}
    fused = []
    for doc in kw_rank.keys() | sem_rank.keys():
        score = 0.0
        if doc in kw_rank:
            score += (1 - semantic_weight) / (RRF_K + kw_rank[doc])
        if doc in sem_rank:
            score += semantic_weight / (RRF_K + sem_rank[doc])
        fused.append((doc, score, kw_rank.get(doc), sem_rank.get(doc)))
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


class SearchEngine:
    def __init__(self, products: list[Product], embedder: Embedder | None = None) -> None:
        self.products = products
        self.keyword = KeywordIndex()
        self.keyword.build(products)
        self.semantic = SemanticIndex(embedder or default_embedder())
        self.semantic.build(products)

    # ---- filtering -------------------------------------------------------
    def _matches(self, p: Product, f: Filters) -> bool:
        if f.category and p.category.lower() not in {c.lower() for c in f.category}:
            return False
        if f.brand and p.brand.lower() not in {b.lower() for b in f.brand}:
            return False
        if f.min_price is not None and p.price < f.min_price:
            return False
        if f.max_price is not None and p.price > f.max_price:
            return False
        if f.min_rating is not None and p.rating < f.min_rating:
            return False
        if f.in_stock is not None and p.in_stock != f.in_stock:
            return False
        return True

    def _candidates(self, f: Filters) -> set[int] | None:
        if f == Filters():
            return None  # no filters: search everything
        return {i for i, p in enumerate(self.products) if self._matches(p, f)}

    # ---- facets ----------------------------------------------------------
    def _facets(self, doc_ids: list[int]) -> dict[str, dict[str, int]]:
        cats, brands, prices = Counter(), Counter(), Counter()
        for i in doc_ids:
            p = self.products[i]
            cats[p.category] += 1
            brands[p.brand] += 1
            prices[_price_bucket(p.price)] += 1
        return {"category": dict(cats), "brand": dict(brands), "price": dict(prices)}

    # ---- search ----------------------------------------------------------
    def search(self, req: SearchRequest) -> SearchResponse:
        candidates = self._candidates(req.filters)
        if candidates is not None and not candidates:
            return SearchResponse(query=req.query, mode=req.mode, total=0, hits=[], facets={})

        corrected_words = self.keyword.correct(req.query)
        corrected = (
            " ".join(corrected_words) if corrected_words != surface_tokens(req.query) else None
        )

        kw = sem = []
        if req.mode in (SearchMode.keyword, SearchMode.hybrid):
            kw = self.keyword.search(req.query, candidates)
        if req.mode in (SearchMode.semantic, SearchMode.hybrid):
            # Embed the spell-corrected query so typos don't derail semantic search.
            sem = self.semantic.search(corrected or req.query, candidates)

        if req.mode == SearchMode.keyword:
            ranked = [(d, s, r, None) for r, (d, s) in enumerate(kw, 1)]
        elif req.mode == SearchMode.semantic:
            ranked = [(d, s, None, r) for r, (d, s) in enumerate(sem, 1)]
        else:
            ranked = reciprocal_rank_fusion(kw, sem, req.semantic_weight)

        all_ids = [d for d, *_ in ranked]
        page = ranked[req.offset : req.offset + req.limit]
        hits = [
            Hit(product=self.products[d], score=round(s, 6), keyword_rank=kr, semantic_rank=sr)
            for d, s, kr, sr in page
        ]
        return SearchResponse(
            query=req.query,
            corrected_query=corrected,
            mode=req.mode,
            total=len(all_ids),
            hits=hits,
            facets=self._facets(all_ids),
        )

    def autocomplete(self, prefix: str, limit: int = 8) -> list[str]:
        """Prefix-match product titles, most popular (highest rated) first."""
        prefix = prefix.strip().lower()
        if not prefix:
            return []
        matches = [
            p for p in self.products
            if p.title.lower().startswith(prefix)
            or any(w.startswith(prefix) for w in p.title.lower().split())
        ]
        matches.sort(key=lambda p: (not p.title.lower().startswith(prefix), -p.rating))
        return [p.title for p in matches[:limit]]


def _price_bucket(price: float) -> str:
    for upper, label in ((25, "<$25"), (100, "$25-100"), (500, "$100-500")):
        if price < upper:
            return label
    return "$500+"
