const GRADE = { 3: "Exact match", 2: "Good match", 1: "Related" };

export default function ProductCard({ hit }) {
  const { product: p, keyword_rank, semantic_rank, llm_relevance, llm_reason } = hit;
  return (
    <article className="card">
      <div className="card-top">
        <span className="category">{p.category}</span>
        {!p.in_stock && <span className="oos">Out of stock</span>}
      </div>
      <h3>{p.title}</h3>
      <div className="brand">{p.brand}</div>
      <p className="desc">{p.description}</p>
      <div className="card-bottom">
        <span className="price">${p.price.toFixed(2)}</span>
        <span className="rating" aria-label={`Rated ${p.rating} out of 5`}>★ {p.rating}</span>
      </div>
      <div className="why">
        {keyword_rank && <span className="badge kw" title="Rank in keyword (BM25) results">KW #{keyword_rank}</span>}
        {semantic_rank && <span className="badge sem" title="Rank in semantic results">SEM #{semantic_rank}</span>}
        {llm_relevance != null && <span className="badge llm">{GRADE[llm_relevance] ?? "LLM graded"}</span>}
      </div>
      {llm_reason && <p className="reason">“{llm_reason}”</p>}
    </article>
  );
}
