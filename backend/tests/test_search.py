import json
from pathlib import Path

import pytest

from search import SearchEngine
from search.ai_search import AISearch
from search.embeddings import HashingEmbedder
from search.engine import reciprocal_rank_fusion
from search.llm import QueryUnderstanding, RankedProduct, RerankResult
from search.models import AISearchRequest, Filters, Product, SearchMode, SearchRequest
from search.text import correct_token, stem, tokenize

DATA = Path(__file__).parent.parent / "data" / "products.json"


@pytest.fixture(scope="module")
def engine() -> SearchEngine:
    products = [Product(**p) for p in json.loads(DATA.read_text("utf-8"))]
    return SearchEngine(products, HashingEmbedder())


def ids(resp):
    return [h.product.id for h in resp.hits]


# ---- text analysis -------------------------------------------------------
def test_stem_merges_plurals():
    assert stem("boots") == stem("boot")
    assert stem("batteries") == "battery"
    assert stem("glass") == "glass"


def test_tokenize_drops_stopwords():
    assert tokenize("Shoes for the gym") == ["shoe", "gym"]


def test_typo_correction():
    vocab = {"hiking": 3, "boot": 5, "blender": 1}
    assert correct_token("hikng", vocab) == "hiking"
    assert correct_token("bot", vocab) == "bot"  # too short to correct safely


# ---- keyword -------------------------------------------------------------
def test_keyword_exact_match(engine):
    resp = engine.search(SearchRequest(query="air fryer", mode=SearchMode.keyword))
    assert ids(resp)[0] == "p033"


def test_keyword_title_outranks_description(engine):
    resp = engine.search(SearchRequest(query="espresso", mode=SearchMode.keyword))
    assert ids(resp)[0] == "p031"


def test_keyword_synonyms(engine):
    resp = engine.search(SearchRequest(query="couch", mode=SearchMode.keyword))
    assert "p020" in ids(resp)[:3]


def test_keyword_typo_tolerance(engine):
    resp = engine.search(SearchRequest(query="espreso machne", mode=SearchMode.keyword))
    assert resp.corrected_query == "espresso machine"
    assert ids(resp)[0] == "p031"


def test_typo_corrected_before_stemming(engine):
    # "hiking" stems to "hik", 2 edits from "hikng"; correction must use surface words.
    resp = engine.search(SearchRequest(query="hikng bots", mode=SearchMode.keyword))
    assert resp.corrected_query == "hiking boots"
    assert ids(resp)[0] == "p001"


# ---- filters & facets ----------------------------------------------------
def test_price_filter(engine):
    resp = engine.search(SearchRequest(query="shoes", filters=Filters(max_price=100)))
    assert resp.hits and all(h.product.price <= 100 for h in resp.hits)


def test_brand_filter_case_insensitive(engine):
    resp = engine.search(SearchRequest(query="laptop", filters=Filters(brand=["voltix"])))
    assert resp.hits and all(h.product.brand == "Voltix" for h in resp.hits)


def test_filters_with_no_candidates(engine):
    resp = engine.search(SearchRequest(query="laptop", filters=Filters(max_price=1)))
    assert resp.total == 0 and resp.hits == []


def test_facets_count_all_results(engine):
    resp = engine.search(SearchRequest(query="wireless", mode=SearchMode.keyword, limit=1))
    assert sum(resp.facets["category"].values()) == resp.total


# ---- hybrid --------------------------------------------------------------
def test_rrf_rewards_agreement():
    kw = [(1, 9.0), (2, 5.0), (3, 1.0)]
    sem = [(2, 0.9), (4, 0.8), (1, 0.1)]
    fused = [d for d, *_ in reciprocal_rank_fusion(kw, sem, 0.5)]
    assert fused[:2] == [2, 1]  # in both lists beats top of only one


def test_rrf_weight_extremes():
    kw, sem = [(1, 1.0)], [(2, 1.0)]
    assert reciprocal_rank_fusion(kw, sem, 0.0)[0][0] == 1
    assert reciprocal_rank_fusion(kw, sem, 1.0)[0][0] == 2


def test_hybrid_reports_both_ranks(engine):
    resp = engine.search(SearchRequest(query="noise cancelling headphones"))
    top = resp.hits[0]
    assert top.product.id == "p012"
    assert top.keyword_rank is not None and top.semantic_rank is not None


def test_pagination(engine):
    page1 = engine.search(SearchRequest(query="shoes", limit=2))
    page2 = engine.search(SearchRequest(query="shoes", limit=2, offset=2))
    assert not set(ids(page1)) & set(ids(page2))


def test_autocomplete(engine):
    assert engine.autocomplete("brew")[0].startswith("Brewmaster")


# ---- AI pipeline (fake LLM, no network) ------------------------------------
class FakeLLM:
    def __init__(self, understanding=None, rerank=None, fail=False):
        self.understanding, self.rerank, self.fail = understanding, rerank, fail
        self.calls = []

    def structured(self, system, user, output_type):
        self.calls.append(output_type.__name__)
        if self.fail:
            raise RuntimeError("boom")
        if output_type is QueryUnderstanding:
            return self.understanding
        return self.rerank


def test_ai_extracts_filters(engine):
    llm = FakeLLM(understanding=QueryUnderstanding(
        search_text="running shoes", categories=["Footwear"], max_price=100, intent="cheap runners"))
    resp = AISearch(engine, llm).search(AISearchRequest(query="running shoes under $100", rerank=False))
    assert resp.hits and all(h.product.price <= 100 for h in resp.hits)
    assert resp.interpreted["applied_filters"]["max_price"] == 100
    assert ids(resp)[0] == "p002"


def test_ai_drops_hallucinated_brand(engine):
    llm = FakeLLM(understanding=QueryUnderstanding(
        search_text="headphones", brands=["NotARealBrand"], intent="x"))
    resp = AISearch(engine, llm).search(AISearchRequest(query="headphones", rerank=False))
    assert "brand" not in resp.interpreted["applied_filters"]


def test_explicit_filters_win(engine):
    llm = FakeLLM(understanding=QueryUnderstanding(search_text="laptop", max_price=5000, intent="x"))
    req = AISearchRequest(query="laptop", rerank=False, filters=Filters(max_price=1500))
    resp = AISearch(engine, llm).search(req)
    assert resp.interpreted["applied_filters"]["max_price"] == 1500


def test_ai_relaxes_filters_when_empty(engine):
    llm = FakeLLM(understanding=QueryUnderstanding(search_text="laptop", max_price=1, intent="x"))
    resp = AISearch(engine, llm).search(AISearchRequest(query="laptop for $1", rerank=False))
    assert resp.hits and resp.interpreted["filters_relaxed"]


def test_rerank_reorders_and_drops_irrelevant(engine):
    rerank = RerankResult(ranking=[
        RankedProduct(product_id="p015", relevance=3, reason="the phone itself"),
        RankedProduct(product_id="p016", relevance=0, reason="a case, not a phone"),
    ])
    llm = FakeLLM(rerank=rerank)
    resp = AISearch(engine, llm).search(AISearchRequest(query="nova phone", parse_query=False))
    assert resp.reranked
    assert ids(resp)[0] == "p015" and "p016" not in ids(resp)
    assert resp.hits[0].llm_reason == "the phone itself"


def test_llm_failure_falls_back_to_retrieval(engine):
    resp = AISearch(engine, FakeLLM(fail=True)).search(AISearchRequest(query="air fryer"))
    assert ids(resp)[0] == "p033"
    assert not resp.reranked and resp.interpreted is None
