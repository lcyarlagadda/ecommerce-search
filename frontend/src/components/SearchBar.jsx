import { useEffect, useState } from "react";
import { autocomplete } from "../api.js";

export default function SearchBar({ value, onChange, onSubmit }) {
  const [suggestions, setSuggestions] = useState([]);
  const [open, setOpen] = useState(false);

  // Debounce autocomplete so we don't call the API on every keystroke.
  useEffect(() => {
    const t = setTimeout(async () => setSuggestions(await autocomplete(value)), 150);
    return () => clearTimeout(t);
  }, [value]);

  const submit = (q) => {
    setOpen(false);
    onSubmit(q);
  };

  return (
    <form
      className="searchbar"
      role="search"
      onSubmit={(e) => {
        e.preventDefault();
        submit(value);
      }}
    >
      <input
        aria-label="Search products"
        placeholder="Search products, or describe what you need…"
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
          setOpen(true);
        }}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
      />
      <button type="submit">Search</button>
      {open && suggestions.length > 0 && (
        <ul className="suggestions" role="listbox">
          {suggestions.map((s) => (
            <li key={s} role="option" onMouseDown={() => { onChange(s); submit(s); }}>
              {s}
            </li>
          ))}
        </ul>
      )}
    </form>
  );
}
