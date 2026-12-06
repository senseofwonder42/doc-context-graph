"""Corpus vocabulary: document frequencies, discriminative terms per section, glossary.

Everything here is deterministic (no LLM): it is what the diagnostic tool needs to
compare a rewritten query with the vocabulary actually used by the target sections.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from doc_context.models import Section
from doc_context.text import STOPWORDS, normalize, stem, strip_accents, term_keys

TOP_TERMS_PER_SECTION = 25
_MAX_USED_IN = 200

_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9&]{1,9}s?\b")
# "Long Form (ACR)"
_DEF_PAREN_AFTER = re.compile(r"((?:[\w'’-]+[ \t]+){1,10}?[\w'’-]+)\s*\(\s*([A-Z][A-Z0-9&]{1,9})\s*\)")
# "ACR (Long Form)"
_DEF_PAREN_BEFORE = re.compile(r"\b([A-Z][A-Z0-9&]{1,9})\s*\(\s*([^()]{4,80})\)")
# « terme » désigne / means ...
_DEF_TERM = re.compile(
    r"[«\"“]\s*([^»\"”]{2,60}?)\s*[»\"”]\s*(?:,\s*)?"
    r"(?:désigne|designe|signifie|s['’]entend|correspond à|means|refers to|shall mean)",
    re.IGNORECASE,
)
_DEF_ON_ENTEND = re.compile(
    r"(?:on entend par|est appelé|sont appelés)\s+[«\"“]?([^,:»\"”.]{2,60})", re.IGNORECASE
)
_ELISION_RE = re.compile(r"^(?:[dlj]|qu)['’]", re.IGNORECASE)
_CONNECTORS = {
    "de",
    "du",
    "des",
    "la",
    "le",
    "les",
    "l",
    "d",
    "et",
    "a",
    "au",
    "aux",
    "of",
    "and",
    "the",
    "for",
    "en",
    "pour",
}


def _initials_match(acronym: str, phrase: str) -> str | None:
    """Return the shortest suffix of `phrase` whose content-word initials spell `acronym`."""
    letters = [c for c in acronym.upper() if c.isalpha()]
    if acronym.endswith("s") and len(letters) > 2:
        letters = letters[:-1]
    toks = re.findall(r"[\w'’-]+", phrase)
    for start in range(len(toks) - 1, -1, -1):
        cand = toks[start:]
        initials = [
            strip_accents(t[0]).upper()
            for t in (_ELISION_RE.sub("", w) for w in cand)
            if t and strip_accents(t).lower() not in _CONNECTORS
        ]
        if initials == letters:
            return " ".join(cand)
        if len(initials) > len(letters):
            break
    return None


def _written_lowercase(word: str, surfaces: dict[str, Counter[str]]) -> bool:
    """True if `word` also appears in lowercase in the corpus (so it is a word, not an acronym)."""
    key = stem(strip_accents(word).lower())
    return any(form.islower() for form in surfaces.get(key, {}))


def _is_term(key: str) -> bool:
    """Reject formula noise: every part must be alphabetic and at least 3 letters long."""
    return all(len(part) >= 3 and part.isalpha() for part in key.split())


def extract_definitions(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Acronym definitions [(ACR, expansion)] and defined terms found in `text`."""
    acr: list[tuple[str, str]] = []
    for m in _DEF_PAREN_AFTER.finditer(text):
        expansion = _initials_match(m.group(2), m.group(1))
        if expansion:
            acr.append((m.group(2), expansion))
    for m in _DEF_PAREN_BEFORE.finditer(text):
        expansion = _initials_match(m.group(1), m.group(2))
        if expansion:
            acr.append((m.group(1), expansion))
    terms = [m.group(1).strip() for m in _DEF_TERM.finditer(text)]
    terms += [m.group(1).strip() for m in _DEF_ON_ENTEND.finditer(text)]
    return acr, terms


def build_vocab(sections: list[Section], pages_by_doc: dict[str, list[str]]) -> dict[str, Any]:
    """Compute vocab.json content.

    - ``df``: term key -> number of pages containing it (IDF base, pages = units)
    - ``n_units``: number of pages
    - ``surface``: term key -> most frequent surface form
    - ``section_terms``: section id -> [[surface, key, score], ...]
    - ``glossary``: acronym -> {expansions, defined_in, used_in}
    - ``defined_terms``: term -> [section ids]
    """
    df: Counter[str] = Counter()
    surfaces: dict[str, Counter[str]] = defaultdict(Counter)
    n_units = 0
    for pages in pages_by_doc.values():
        for page in pages:
            n_units += 1
            keys = set()
            for key, surface in term_keys(page):
                keys.add(key)
                surfaces[key][surface] += 1
            df.update(keys)
    n_units = max(n_units, 1)

    def idf(key: str) -> float:
        return math.log((n_units + 1) / (df.get(key, 0) + 0.5))

    section_terms: dict[str, list[list[Any]]] = {}
    glossary: dict[str, dict[str, Any]] = {}
    defined_terms: dict[str, list[str]] = defaultdict(list)
    acr_usage: dict[str, list[str]] = defaultdict(list)

    for sec in sections:
        tf: Counter[str] = Counter(k for k, _ in term_keys(sec.text or sec.title))
        scored = []
        for key, count in tf.items():
            if not _is_term(key):
                continue
            boost = 1.2 if " " in key else 1.0
            scored.append((key, (1 + math.log(count)) * idf(key) * boost))
        scored.sort(key=lambda x: -x[1])
        section_terms[sec.id] = [
            [surfaces[k].most_common(1)[0][0] if surfaces.get(k) else k, k, round(s, 3)]
            for k, s in scored[:TOP_TERMS_PER_SECTION]
        ]

        own = sec.own_text or ""
        acr_defs, terms = extract_definitions(own)
        for acronym, expansion in acr_defs:
            entry = glossary.setdefault(acronym, {"expansions": {}, "defined_in": [], "used_in": []})
            same = next(
                (e for e in entry["expansions"] if normalize(e) == normalize(expansion)), expansion
            )
            entry["expansions"][same] = entry["expansions"].get(same, 0) + 1
            if sec.id not in entry["defined_in"]:
                entry["defined_in"].append(sec.id)
        for term in terms:
            if sec.id not in defined_terms[term]:
                defined_terms[term].append(sec.id)
        for acronym in set(_ACRONYM_RE.findall(own)):
            if acronym.lower() not in STOPWORDS:
                acr_usage[acronym].append(sec.id)

    for acronym, used in acr_usage.items():
        if acronym in glossary:
            glossary[acronym]["used_in"] = used[:_MAX_USED_IN]
            glossary[acronym]["used_count"] = len(used)
        elif len(used) >= 2 and len(acronym) <= 5 and not _written_lowercase(acronym, surfaces):
            # Undefined acronym used in several sections (uppercase words that also exist
            # in lowercase, e.g. headings in capitals, are not acronyms).
            glossary[acronym] = {
                "expansions": {},
                "defined_in": [],
                "used_in": used[:_MAX_USED_IN],
                "used_count": len(used),
            }

    return {
        "n_units": n_units,
        "df": dict(df),
        "surface": {k: c.most_common(1)[0][0] for k, c in surfaces.items()},
        "section_terms": section_terms,
        "glossary": glossary,
        "defined_terms": dict(defined_terms),
    }


def section_vector(sec: Section, df: dict[str, int], n_units: int, top: int = 40) -> dict[str, float]:
    """L2-normalized tf-idf vector on the section's own text (subsections excluded)."""
    tf: Counter[str] = Counter(k for k, _ in term_keys(sec.own_text or ""))
    weights = {
        k: (1 + math.log(c)) * math.log((n_units + 1) / (df.get(k, 0) + 0.5))
        for k, c in tf.items()
        if _is_term(k)
    }
    best = sorted(weights.items(), key=lambda x: -x[1])[:top]
    norm = math.sqrt(sum(w * w for _, w in best)) or 1.0
    return {k: w / norm for k, w in best if w > 0}


def normalize_label(text: str) -> str:
    return normalize(text).replace(" ", "")
