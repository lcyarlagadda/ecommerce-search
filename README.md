# Hybrid Product Search

![](docs/header.svg)

Hybrid Product Search is an e-commerce search engine that finds the right product whether a shopper types `air fryer`, misspells it as `hikng bots`, or describes a need like *"something to block out noise on a long flight"*. Keyword search is precise but literal. It ranks *wooden building blocks* second for that flight query because both contain the word "block". Semantic search understands meaning but can miss exact model names and brands. This project runs both: **BM25** for keyword relevance and **Sentence-BERT embeddings** for semantic matching, fused with **Reciprocal Rank Fusion**. An optional **LLM layer (Claude)** turns natural-language constraints like *"under $100"* into structured filters and reranks the top results, explaining each pick in one line.

## Features

| | |
|---|---|
| **Keyword search** | Field-weighted BM25 (title > brand > category > tags > description), synonym expansion (`couch` → `sofa`), typo tolerance (`espreso machne` → `espresso machine`) |
| **Semantic search** | `all-MiniLM-L6-v2` sentence embeddings with cosine similarity. The index sits behind a small interface, so FAISS or pgvector can replace it at scale |
| **Hybrid ranking** | Reciprocal Rank Fusion with a tunable keyword/semantic weight. RRF fuses by rank, so unbounded BM25 scores and cosine similarities never need calibrating against each other |
| **AI search** | The LLM extracts filters with structured outputs (validated Pydantic objects), checks them against the real catalog, relaxes them if they return nothing, then reranks the top 20 with a reason for each pick. If the LLM is unavailable it falls back to plain hybrid search |
| **Shopping UX** | Faceted filters (category, brand, price, stock), autocomplete, pagination, "showing results for" spelling correction |
| **Evaluation** | 23 labeled queries scored with NDCG@10, MRR, and Recall@5 for each search mode |

## Architecture

```
                         ┌───────────────── /ai-search only ─────────────────┐
 "hikng boots under $150"│  LLM query understanding (structured output)      │
          │              │  → search_text="hiking boots", max_price=150      │
          ▼              └───────────────────────────────────────────────────┘
   ┌─────────────┐   ┌──────────────┐
   │ Filters     │──▶│ BM25 index   │──┐
   │ (candidates)│   └──────────────┘  │   ┌──────────────┐   ┌──────────────┐
   │             │   ┌──────────────┐  ├──▶│ RRF fusion   │──▶│ LLM rerank   │──▶ results + facets
   │             │──▶│ Vector index │──┘   └──────────────┘   │ (AI search)  │
   └─────────────┘   └──────────────┘                         └──────────────┘
```

```
backend/
  apis/main.py         FastAPI: /search, /ai-search, /autocomplete, /health
  search/
    text.py            tokenizing, stemming, synonyms, edit-distance spelling correction
    keyword.py         BM25F inverted index
    embeddings.py      Sentence-Transformers embedder + dependency-free fallback
    semantic.py        vector index (exact cosine)
    engine.py          filters, RRF fusion, facets, autocomplete
    llm.py             Claude query parser + reranker (structured outputs)
    ai_search.py       the AI pipeline that ties it together
  eval/                labeled queries + metrics script
  tests/               23 tests (the LLM is faked, so they run offline)
frontend/              React + Vite search UI
```

## Results

Offline evaluation on 23 hand-labeled queries across five query types (`python -m eval.run_eval`):

| NDCG@10 | Keyword | Synonym | Typo | Semantic | Constraint | **All** |
|---|---|---|---|---|---|---|
| Keyword (BM25) | 0.988 | 0.834 | 0.945 | 0.886 | 0.819 | 0.898 |
| Semantic | 0.996 | 0.947 | 1.000 | 0.860 | 0.810 | 0.917 |
| **Hybrid (RRF)** | 0.994 | 0.958 | 0.994 | **0.980** | **0.877** | **0.968** |

Hybrid search beats both single methods overall and reaches Recall@5 = 1.0. The weakest category is *constraint* queries ("running shoes under $100"), because neither retriever understands prices. The AI pipeline exists for these queries. To score it, run `python -m eval.run_eval --ai` (this calls the Claude API).

## Set up
```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For AI search, sign in to the Claude API (or set `ANTHROPIC_API_KEY`):
```
ant auth login
```

## Run backend APIs
Run these commands in one terminal to start the backend APIs. The first run downloads the embedding model (~90 MB).
```
cd backend
uvicorn apis.main:app --reload --port 8000
```
Interactive API docs: http://localhost:8000/docs

## Run frontend
Run these commands in a second terminal to start the frontend. Make sure you have Node and npm installed.
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

## Tests and evaluation
```
cd backend
pytest -q
python -m eval.run_eval                     # keyword vs semantic vs hybrid
python -m eval.run_eval --ai                # + LLM pipeline (uses the Claude API)
python -m eval.run_eval --embedder hashing  # no model download
```

## Example API call
```bash
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "trainers for jogging", "mode": "hybrid", "filters": {"max_price": 100}}'
```

## Design notes
- **Why RRF instead of adding scores?** BM25 scores are unbounded and depend on the query, while cosine similarity sits in [-1, 1]. A weighted sum of the two needs per-query normalization that breaks easily. RRF uses only each item's rank, which makes it robust and parameter-light.
- **Why filter before retrieval?** Ranking inside the filtered candidate set means a filtered page always holds the best *matching* items, rather than the top-k overall with most of them filtered away afterwards.
- **Correct spelling before stemming.** `hiking` stems to `hik`, which is two edits away from `hikng`. Correcting against the unstemmed vocabulary first raised typo-query NDCG from 0.64 to 0.95.
- **Never trust the LLM's filters blindly.** Extracted brands and categories are checked against the catalog, explicit UI filters always win, and an empty result relaxes the LLM's filters instead of showing an empty page.
- **Scaling path:** swap `SemanticIndex` for an ANN index (FAISS HNSW, pgvector, OpenSearch k-NN), move BM25 to Elasticsearch/OpenSearch, and cache LLM query parses by normalized query.

## Demo

Link for the demo video: _coming soon_
