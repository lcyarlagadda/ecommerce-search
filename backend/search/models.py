from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Product(BaseModel):
    id: str
    title: str
    description: str = ""
    brand: str = ""
    category: str = ""
    tags: list[str] = Field(default_factory=list)
    price: float = 0.0
    rating: float = 0.0
    in_stock: bool = True


class SearchMode(str, Enum):
    keyword = "keyword"
    semantic = "semantic"
    hybrid = "hybrid"


class Filters(BaseModel):
    category: Optional[list[str]] = None
    brand: Optional[list[str]] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_rating: Optional[float] = None
    in_stock: Optional[bool] = None


class SearchRequest(BaseModel):
    query: str
    mode: SearchMode = SearchMode.hybrid
    filters: Filters = Field(default_factory=Filters)
    limit: int = Field(10, ge=1, le=100)
    offset: int = Field(0, ge=0)
    # Weight of semantic results in hybrid mode (0 = keyword only, 1 = semantic only).
    semantic_weight: float = Field(0.5, ge=0.0, le=1.0)


class Hit(BaseModel):
    product: Product
    score: float
    keyword_rank: Optional[int] = None
    semantic_rank: Optional[int] = None
    llm_relevance: Optional[int] = None
    llm_reason: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    corrected_query: Optional[str] = None
    mode: SearchMode
    total: int
    hits: list[Hit]
    facets: dict[str, dict[str, int]]
    # Set by the AI pipeline: what the LLM understood and which filters it applied.
    interpreted: Optional[dict] = None
    reranked: bool = False


class AISearchRequest(BaseModel):
    query: str
    limit: int = Field(10, ge=1, le=50)
    parse_query: bool = True
    rerank: bool = True
    rerank_depth: int = Field(20, ge=1, le=50)
    # Explicit filters from the UI always win over ones the LLM extracted.
    filters: Filters = Field(default_factory=Filters)
