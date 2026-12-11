const LABELS = {
  category: "Category",
  brand: "Brand",
  min_price: "Min $",
  max_price: "Max $",
  min_rating: "Rating ≥",
  in_stock: "In stock",
};

export default function AIInsight({ interpreted, reranked }) {
  const filters = Object.entries(interpreted.applied_filters || {});
  return (
    <div className="insight">
      <div className="insight-title">AI understood: {interpreted.intent}</div>
      <div className="insight-row">
        Searching for <strong>“{interpreted.search_text}”</strong>
        {filters.map(([k, v]) => (
          <span key={k} className="chip static">
            {LABELS[k] ?? k}: {Array.isArray(v) ? v.join(", ") : String(v)}
          </span>
        ))}
      </div>
      {interpreted.filters_relaxed && (
        <div className="insight-note">No exact matches with those filters, so they were relaxed.</div>
      )}
      {reranked && <div className="insight-note">Results reranked by the LLM.</div>}
    </div>
  );
}
