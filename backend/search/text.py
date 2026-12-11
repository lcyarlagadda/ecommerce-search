"""Text analysis: tokenizing, light stemming, synonyms and typo correction."""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an and are as at be by for from has in is it of on or that the to with "
    "i me my we our you your want need looking some".split()
)

# Query-time synonym expansion. Keys and values are stemmed tokens.
SYNONYMS: dict[str, list[str]] = {
    "sneaker": ["shoe", "trainer"],
    "trainer": ["shoe", "sneaker"],
    "laptop": ["notebook"],
    "notebook": ["laptop"],
    "tv": ["television"],
    "television": ["tv"],
    "headphone": ["earphone", "headset"],
    "earbud": ["earphone", "headphone"],
    "couch": ["sofa"],
    "sofa": ["couch"],
    "phone": ["smartphone"],
    "cellphone": ["smartphone", "phone"],
}


def stem(token: str) -> str:
    """A deliberately small suffix stripper: enough to merge plural/verb forms."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("es", "e"), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                return token
            return token[: -len(suffix)] + repl
    return token


def surface_tokens(text: str) -> list[str]:
    """Lower-cased words with stopwords removed, before stemming."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in surface_tokens(text)]


def expand_synonyms(tokens: list[str]) -> list[tuple[str, float]]:
    """Return (token, weight) pairs. Original tokens weigh 1.0, synonyms 0.5."""
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for t in tokens:
        if t not in seen:
            out.append((t, 1.0))
            seen.add(t)
    for t in tokens:
        for syn in SYNONYMS.get(t, []):
            if syn not in seen:
                out.append((syn, 0.5))
                seen.add(syn)
    return out


def edit_distance(a: str, b: str, max_dist: int) -> int:
    """Levenshtein distance with early exit once it exceeds max_dist."""
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > max_dist:
            return max_dist + 1
        prev = cur
    return prev[-1]


def max_typos(token: str) -> int:
    if len(token) <= 3:
        return 0
    return 1 if len(token) <= 7 else 2


def correct_token(token: str, vocabulary: dict[str, int]) -> str:
    """Map an unknown token to the closest, most frequent vocabulary term."""
    if token in vocabulary or token.isdigit():
        return token
    limit = max_typos(token)
    if limit == 0:
        return token
    best, best_key = token, None
    for term, df in vocabulary.items():
        d = edit_distance(token, term, limit)
        if d <= limit:
            key = (d, -df)
            if best_key is None or key < best_key:
                best, best_key = term, key
    return best
