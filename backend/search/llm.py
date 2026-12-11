"""LLM layer: natural-language query understanding and listwise reranking.

Both features use Claude structured outputs, so the response is a validated
Pydantic object rather than free text we have to parse. Every call is wrapped
so that an LLM failure (no credentials, rate limit, timeout, refusal) falls
back to plain retrieval instead of breaking search.
"""
from __future__ import annotations

import logging
from typing import Optional, Protocol, TypeVar

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "claude-opus-5-5"


class LLM(Protocol):
    def structured(self, system: str, user: str, output_type: type[T]) -> T: ...


class ClaudeLLM:
    """Thin wrapper over the Anthropic SDK's structured-output helper."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low") -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        # Search sits on the request path: low effort keeps latency down, and
        # both tasks here are short extraction/ranking jobs.
        self.effort = effort

    def structured(self, system: str, user: str, output_type: type[T]) -> T:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4096,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_format=output_type,
            output_config={"effort": self.effort},
            # If a safety classifier declines, retry on a fallback model server-side.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"LLM returned no structured output ({response.stop_reason})")
        return response.parsed_output


# ---------------------------------------------------------------------------
# Query understanding
# ---------------------------------------------------------------------------
class QueryUnderstanding(BaseModel):
    search_text: str = Field(
        description="The product-describing part of the query, with price/brand/rating "
        "constraints removed and obvious typos fixed. E.g. 'running shoes'."
    )
    categories: list[str] = Field(
        default_factory=list, description="Categories from the catalog list that fit the query."
    )
    brands: list[str] = Field(
        default_factory=list, description="Brands the user explicitly asked for, from the catalog list."
    )
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_rating: Optional[float] = None
    in_stock_only: bool = False
    intent: str = Field(description="One short sentence describing what the shopper wants.")


QUERY_SYSTEM = """You turn e-commerce search queries into structured search parameters.

Catalog categories: {categories}
Catalog brands: {brands}

Rules:
- Only use categories and brands exactly as they appear in the lists above. If none fit, leave the list empty.
- Only set a brand when the shopper names it; do not infer one from the product type.
- Turn price phrases into numbers: "under $100" -> max_price 100, "at least 50 dollars" -> min_price 50,
  "cheap" or "budget" -> no number (leave unset; it is subjective).
- "highly rated" or "best reviewed" -> min_rating 4.5. "in stock" or "available now" -> in_stock_only.
- search_text keeps the words that describe the product itself, including use case and attributes
  ("waterproof hiking boots for winter"), and drops the constraints you extracted."""


class QueryParser:
    def __init__(self, llm: LLM, categories: list[str], brands: list[str]) -> None:
        self.llm = llm
        self.system = QUERY_SYSTEM.format(
            categories=", ".join(sorted(categories)), brands=", ".join(sorted(brands))
        )
        self._valid_categories = {c.lower(): c for c in categories}
        self._valid_brands = {b.lower(): b for b in brands}

    def parse(self, query: str) -> Optional[QueryUnderstanding]:
        try:
            qu = self.llm.structured(self.system, f"Query: {query}", QueryUnderstanding)
        except Exception as exc:
            log.warning("query parsing failed, using raw query: %s", exc)
            return None
        # Never trust the model to stay inside the catalog: drop anything unknown.
        qu.categories = [self._valid_categories[c.lower()] for c in qu.categories
                         if c.lower() in self._valid_categories]
        qu.brands = [self._valid_brands[b.lower()] for b in qu.brands
                     if b.lower() in self._valid_brands]
        if not qu.search_text.strip():
            qu.search_text = query
        return qu


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------
class RankedProduct(BaseModel):
    product_id: str
    relevance: int = Field(description="0 = irrelevant, 1 = loosely related, 2 = good match, 3 = exact match")
    reason: str = Field(description="Under 15 words: why this product does or does not fit.")


class RerankResult(BaseModel):
    ranking: list[RankedProduct]


RERANK_SYSTEM = """You are a relevance judge for an e-commerce search engine.

Given a shopper's query and candidate products, grade every candidate:
3 = exactly what was asked for, 2 = a good match, 1 = loosely related, 0 = irrelevant.
Judge on what the product is and what it is for, not on shared words: a phone case
is not a phone. Return every candidate exactly once, using its product_id."""


class Reranker:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def rerank(self, query: str, products: list[dict]) -> Optional[dict[str, RankedProduct]]:
        """Return {product_id: judgement}, or None if the LLM call failed."""
        if not products:
            return {}
        lines = [
            f"- product_id={p['id']} | {p['title']} | {p['brand']} | {p['category']} | "
            f"${p['price']:.2f} | {p['description'][:200]}"
            for p in products
        ]
        user = f"Query: {query}\n\nCandidates:\n" + "\n".join(lines)
        try:
            result = self.llm.structured(RERANK_SYSTEM, user, RerankResult)
        except Exception as exc:
            log.warning("rerank failed, keeping retrieval order: %s", exc)
            return None
        valid = {p["id"] for p in products}
        return {r.product_id: r for r in result.ranking if r.product_id in valid}
