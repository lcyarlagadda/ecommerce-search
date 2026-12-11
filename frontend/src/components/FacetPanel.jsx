const PRICE_RANGES = {
  "<$25": [null, 25],
  "$25-100": [25, 100],
  "$100-500": [100, 500],
  "$500+": [500, null],
};

function toggle(list, value) {
  const next = list?.includes(value) ? list.filter((v) => v !== value) : [...(list || []), value];
  return next.length ? next : null;
}

export default function FacetPanel({ facets, filters, onChange }) {
  if (!facets || !facets.category) return <aside className="facets" />;
  const set = (patch) => onChange({ ...filters, ...patch });
  const activePrice = Object.entries(PRICE_RANGES).find(
    ([, [lo, hi]]) => filters.min_price === lo && filters.max_price === hi
  )?.[0];

  return (
    <aside className="facets">
      <FacetGroup
        title="Category"
        counts={facets.category}
        selected={filters.category}
        onToggle={(v) => set({ category: toggle(filters.category, v) })}
      />
      <FacetGroup
        title="Brand"
        counts={facets.brand}
        selected={filters.brand}
        onToggle={(v) => set({ brand: toggle(filters.brand, v) })}
      />
      <fieldset>
        <legend>Price</legend>
        {Object.keys(PRICE_RANGES).map((label) => (
          <label key={label}>
            <input
              type="radio"
              name="price"
              checked={activePrice === label}
              onChange={() => {
                const [lo, hi] = PRICE_RANGES[label];
                set({ min_price: lo, max_price: hi });
              }}
            />
            {label} <span className="count">{facets.price?.[label] ?? 0}</span>
          </label>
        ))}
      </fieldset>
      <label className="stock">
        <input
          type="checkbox"
          checked={filters.in_stock === true}
          onChange={(e) => set({ in_stock: e.target.checked ? true : null })}
        />
        In stock only
      </label>
    </aside>
  );
}

function FacetGroup({ title, counts, selected, onToggle }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  return (
    <fieldset>
      <legend>{title}</legend>
      {entries.map(([value, n]) => (
        <label key={value}>
          <input type="checkbox" checked={!!selected?.includes(value)} onChange={() => onToggle(value)} />
          {value} <span className="count">{n}</span>
        </label>
      ))}
    </fieldset>
  );
}
