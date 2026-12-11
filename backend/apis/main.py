"""FastAPI service exposing keyword, semantic, hybrid and AI search."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from search import SearchEngine
from search.ai_search import AISearch
from search.models import AISearchRequest, Product, SearchRequest, SearchResponse

DATA_PATH = Path(os.getenv("PRODUCTS_PATH", Path(__file__).parent.parent / "data" / "products.json"))
FRONTEND_ORIGINS = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173").split(",")


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()  # build indexes and load the embedding model once, at startup
    yield


app = FastAPI(title="E-commerce Search", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=FRONTEND_ORIGINS, allow_methods=["*"], allow_headers=["*"]
)


@lru_cache
def get_engine() -> SearchEngine:
    products = [Product(**p) for p in json.loads(DATA_PATH.read_text(encoding="utf-8"))]
    return SearchEngine(products)


@lru_cache
def get_ai_search() -> AISearch:
    from search.llm import ClaudeLLM

    return AISearch(get_engine(), ClaudeLLM(model=os.getenv("CLAUDE_MODEL", "claude-opus-5-5")))


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    return get_engine().search(req)


@app.post("/ai-search", response_model=SearchResponse)
def ai_search(req: AISearchRequest) -> SearchResponse:
    try:
        ai = get_ai_search()
    except Exception as exc:  # SDK not installed or no credentials
        raise HTTPException(503, f"AI search unavailable: {exc}") from exc
    return ai.search(req)


@app.get("/autocomplete")
def autocomplete(q: str = Query(..., min_length=1), limit: int = 8) -> list[str]:
    return get_engine().autocomplete(q, limit)


@app.get("/health")
def health() -> dict:
    eng = get_engine()
    return {"products": len(eng.products), "embedder": type(eng.semantic.embedder).__name__}
