import { useCallback, useEffect, useState } from "react";
import { search } from "./api.js";
import SearchBar from "./components/SearchBar.jsx";
import ModeToggle from "./components/ModeToggle.jsx";
import FacetPanel from "./components/FacetPanel.jsx";
import ProductCard from "./components/ProductCard.jsx";
import AIInsight from "./components/AIInsight.jsx";

const EXAMPLES = [
  "noise cancelling headphones",
  "block out noise on a long flight",
  "hikng bots",
  "running shoes under $100",
  "gift for a toddler",
];

const EMPTY_FILTERS = { category: null, brand: null, min_price: null, max_price: null, in_stock: null };

export default function App() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [filters, setFilters] = useState(EMPTY_FILTERS);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const run = useCallback(
    async (q = query, m = mode, f = filters) => {
      if (!q.trim()) return;
      setLoading(true);
      setError("");
      try {
        setResult(await search({ query: q, mode: m, filters: f }));
      } catch (e) {
        setError(e.message);
        setResult(null);
      } finally {
        setLoading(false);
      }
    },
    [query, mode, filters]
  );

  // Re-run the current search when the mode or a filter changes.
  useEffect(() => {
    if (result) run(query, mode, filters);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, filters]);

  const submit = (q) => {
    setQuery(q);
    setFilters(EMPTY_FILTERS);
    run(q, mode, EMPTY_FILTERS);
  };

  return (
    <div className="app">
      <header className="hero">
        <h1>Hybrid Product Search</h1>
        <p>BM25 keyword search + sentence embeddings, fused with Reciprocal Rank Fusion, with an optional LLM layer.</p>
        <SearchBar value={query} onChange={setQuery} onSubmit={submit} />
        <ModeToggle mode={mode} onChange={setMode} />
        {!result && (
          <div className="examples">
            Try:{" "}
            {EXAMPLES.map((ex) => (
              <button key={ex} className="chip" onClick={() => submit(ex)}>
                {ex}
              </button>
            ))}
          </div>
        )}
      </header>

      {error && <div className="error">{error}</div>}

      {result && (
        <main className="layout">
          <FacetPanel facets={result.facets} filters={filters} onChange={setFilters} />
          <section className="results">
            <div className="results-meta">
              {loading ? "Searching…" : `${result.total} results for “${result.query}”`}
              {result.corrected_query && (
                <span className="corrected"> · showing results for <em>{result.corrected_query}</em></span>
              )}
            </div>
            {result.interpreted && <AIInsight interpreted={result.interpreted} reranked={result.reranked} />}
            <div className="grid">
              {result.hits.map((h) => (
                <ProductCard key={h.product.id} hit={h} />
              ))}
            </div>
            {!loading && result.hits.length === 0 && <p className="empty">No products matched.</p>}
          </section>
        </main>
      )}
    </div>
  );
}
