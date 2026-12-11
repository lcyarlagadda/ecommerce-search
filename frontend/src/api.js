const BASE = "/api";

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(detail.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

export function search({ query, mode, filters, limit = 20 }) {
  if (mode === "ai") {
    return post("/ai-search", { query, filters, limit });
  }
  return post("/search", { query, mode, filters, limit });
}

export async function autocomplete(q) {
  if (!q.trim()) return [];
  const res = await fetch(`${BASE}/autocomplete?q=${encodeURIComponent(q)}&limit=6`);
  return res.ok ? res.json() : [];
}
