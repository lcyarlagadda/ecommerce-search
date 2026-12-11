"""Offline relevance evaluation: keyword vs semantic vs hybrid (vs AI).

    python -m eval.run_eval                 # retrieval modes only, no API calls
    python -m eval.run_eval --ai            # also run the LLM pipeline (costs tokens)
    python -m eval.run_eval --embedder hashing   # skip downloading the embedding model

Metrics per query type: NDCG@10 (graded relevance), MRR, Recall@5.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from search import SearchEngine
from search.embeddings import HashingEmbedder, SentenceTransformerEmbedder
from search.models import AISearchRequest, Product, SearchMode, SearchRequest

ROOT = Path(__file__).parent.parent


def ndcg(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** rel.get(pid, 0) - 1) / math.log2(i + 2) for i, pid in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranked: list[str], rel: dict[str, int]) -> float:
    for i, pid in enumerate(ranked, 1):
        if rel.get(pid, 0) >= 2:
            return 1 / i
    return 0.0


def recall(ranked: list[str], rel: dict[str, int], k: int = 5) -> float:
    good = {p for p, r in rel.items() if r >= 2}
    return len(good & set(ranked[:k])) / len(good) if good else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", action="store_true", help="include the LLM pipeline")
    ap.add_argument("--embedder", choices=["minilm", "hashing"], default="minilm")
    args = ap.parse_args()

    products = [Product(**p) for p in json.loads((ROOT / "data/products.json").read_text("utf-8"))]
    embedder = HashingEmbedder() if args.embedder == "hashing" else SentenceTransformerEmbedder()
    engine = SearchEngine(products, embedder)
    queries = json.loads((ROOT / "eval/queries.json").read_text("utf-8"))

    systems = {
        m.value: (lambda q, m=m: engine.search(SearchRequest(query=q, mode=m, limit=10)))
        for m in SearchMode
    }
    if args.ai:
        from search.ai_search import AISearch
        from search.llm import ClaudeLLM

        ai = AISearch(engine, ClaudeLLM())
        systems["ai"] = lambda q: ai.search(AISearchRequest(query=q, limit=10))

    # scores[system][query_type][metric] -> list of values
    scores: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item in queries:
        for name, run in systems.items():
            ranked = [h.product.id for h in run(item["query"]).hits]
            for qtype in (item["type"], "ALL"):
                s = scores[name][qtype]
                s["ndcg@10"].append(ndcg(ranked, item["relevant"]))
                s["mrr"].append(mrr(ranked, item["relevant"]))
                s["recall@5"].append(recall(ranked, item["relevant"]))

    types = ["keyword", "synonym", "typo", "semantic", "constraint", "ALL"]
    print(f"embedder: {type(embedder).__name__}   queries: {len(queries)}\n")
    for metric in ("ndcg@10", "mrr", "recall@5"):
        print(f"{metric:<10}" + "".join(f"{t:>12}" for t in types))
        for name in systems:
            row = [sum(v) / len(v) for t in types for v in [scores[name][t][metric]]]
            print(f"  {name:<8}" + "".join(f"{x:>12.3f}" for x in row))
        print()


if __name__ == "__main__":
    main()
