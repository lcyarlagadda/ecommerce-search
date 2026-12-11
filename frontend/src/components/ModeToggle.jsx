const MODES = [
  { id: "keyword", label: "Keyword", hint: "BM25 with typo tolerance and synonyms" },
  { id: "semantic", label: "Semantic", hint: "Embedding similarity" },
  { id: "hybrid", label: "Hybrid", hint: "Both, fused with Reciprocal Rank Fusion" },
  { id: "ai", label: "AI", hint: "LLM query understanding + hybrid + LLM rerank" },
];

export default function ModeToggle({ mode, onChange }) {
  return (
    <div className="modes" role="radiogroup" aria-label="Search mode">
      {MODES.map((m) => (
        <button
          key={m.id}
          role="radio"
          aria-checked={mode === m.id}
          title={m.hint}
          className={mode === m.id ? "mode active" : "mode"}
          onClick={() => onChange(m.id)}
        >
          {m.label}
        </button>
      ))}
    </div>
  );
}
