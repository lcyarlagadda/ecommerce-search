"""AI search pipeline: LLM query understanding -> hybrid retrieval -> LLM rerank.

    "waterproof hikng boots under $150 from Trailpeak"
        |  QueryParser (structured output)
        v
    search_text="waterproof hiking boots", brands=[Trailpeak], max_price=150
        |  SearchEngine (BM25 + embeddings, fused with RRF, filters applied)
        v
    top-k candidates
        |  Reranker (listwise relevance grading)
        v
    final ranking, each hit with a short reason
"""
from __future__ import annotations

from .engine import SearchEngine
from .llm import LLM, QueryParser, Reranker
from .models import AISearchRequest, Filters, SearchMode, SearchRequest, SearchResponse


def _merge_filters(explicit: Filters, parsed: dict) -> Filters:
    merged = explicit.model_copy()
    for field, value in parsed.items():
        if getattr(merged, field) is None and value not in (None, [], False):
            setattr(merged, field, value)
    return merged


class AISearch:
    def __init__(self, engine: SearchEngine, llm: LLM) -> None:
        self.engine = engine
        products = engine.products
        self.parser = QueryParser(
            llm,
            categories=sorted({p.category for p in products}),
            brands=sorted({p.brand for p in products}),
        )
        self.reranker = Reranker(llm)

    def search(self, req: AISearchRequest) -> SearchResponse:
        search_text, filters, interpreted = req.query, req.filters, None

        if req.parse_query:
            qu = self.parser.parse(req.query)
            if qu is not None:
                search_text = qu.search_text
                parsed_filters = {
                    "category": qu.categories or None,
                    "brand": qu.brands or None,
                    "min_price": qu.min_price,
                    "max_price": qu.max_price,
                    "min_rating": qu.min_rating,
                    "in_stock": True if qu.in_stock_only else None,
                }
                filters = _merge_filters(req.filters, parsed_filters)
                interpreted = {"intent": qu.intent, "search_text": search_text,
                               "applied_filters": filters.model_dump(exclude_none=True)}

        depth = max(req.limit, req.rerank_depth) if req.rerank else req.limit
        resp = self.engine.search(
            SearchRequest(query=search_text, mode=SearchMode.hybrid, filters=filters, limit=depth)
        )

        # LLM-extracted filters can be too strict ("Nike" when the catalog has no
        # matching item). Relax them rather than show an empty page.
        if resp.total == 0 and filters != req.filters:
            resp = self.engine.search(
                SearchRequest(query=search_text, mode=SearchMode.hybrid, filters=req.filters, limit=depth)
            )
            if interpreted:
                interpreted["filters_relaxed"] = True

        if req.rerank and resp.hits:
            judgements = self.reranker.rerank(
                req.query, [h.product.model_dump() for h in resp.hits]
            )
            if judgements:
                for h in resp.hits:
                    j = judgements.get(h.product.id)
                    if j:
                        h.llm_relevance, h.llm_reason = j.relevance, j.reason
                # Sort by LLM grade; retrieval order breaks ties. Drop grade-0 items.
                order = {h.product.id: i for i, h in enumerate(resp.hits)}
                resp.hits = sorted(
                    (h for h in resp.hits if h.llm_relevance != 0),
                    key=lambda h: (-(h.llm_relevance if h.llm_relevance is not None else 1),
                                   order[h.product.id]),
                )
                resp.reranked = True

        resp.query = req.query
        resp.hits = resp.hits[: req.limit]
        resp.interpreted = interpreted
        return resp
