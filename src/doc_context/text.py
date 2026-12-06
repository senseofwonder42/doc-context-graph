"""Language-light text helpers (French/English): normalization, tokens, terms."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS: frozenset[str] = frozenset(
    """
    a au aux avec ce ces cet cette dans de des du elle elles en et eux il ils je la le les leur leurs
    lui ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur
    ta te tes toi ton tu un une vos votre vous c d j l m n s t y ete etre est sont etait ont avoir
    a ai as avons avez fait faire peut peuvent doit doivent sera seront tout tous toute toutes
    plus moins tres sans sous entre vers chez dont ainsi alors aussi autre autres cela ceci celui
    celle ceux celles donc lors meme si non oui comme apres avant afin selon depuis pendant
    the of and or to in on at by for with from as is are was were be been being this that these
    those it its an not no yes if then than which who whom whose what when where how all any each
    other such only own same so too very can will shall should would may might must do does did
    has have had into over under about above below between per via
    """.split()
)


def strip_accents(text: str) -> str:
    """Remove diacritics (é -> e)."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize(text: str) -> str:
    """Lowercase, remove accents and collapse whitespace."""
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


def stem(token: str) -> str:
    """Very light stemming: drop a plural 's'/'x' on long words."""
    if len(token) > 4 and token[-1] in "sx" and token[-2] != "s":
        return token[:-1]
    return token


def words(text: str) -> list[str]:
    """Surface words (original case), split on non-alphanumerics."""
    return _WORD_RE.findall(text)


def tokens(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Normalized, stemmed tokens; stopwords dropped unless asked."""
    out: list[str] = []
    for w in _WORD_RE.findall(normalize(text)):
        if not keep_stopwords and (w in STOPWORDS or (len(w) < 2 and not w.isdigit())):
            continue
        out.append(stem(w))
    return out


def term_keys(text: str) -> Iterator[tuple[str, str]]:
    """Yield (key, surface) for unigrams and adjacent-content-word bigrams.

    The key is normalized+stemmed (used for matching), the surface keeps the original
    spelling (used for display / injection in prompts).
    """
    prev: tuple[str, str] | None = None
    for surface in _WORD_RE.findall(text):
        norm = strip_accents(surface).lower()
        if norm in STOPWORDS or len(norm) < 2 or norm.isdigit():
            prev = None
            continue
        key = stem(norm)
        yield key, surface
        if prev is not None:
            yield f"{prev[0]} {key}", f"{prev[1]} {surface}"
        prev = (key, surface)


def contains_term(query_keys: set[str], term_key: str) -> bool:
    """True if every token of `term_key` appears in `query_keys`."""
    return all(part in query_keys for part in term_key.split())


def shingles(text: str, size: int = 5) -> set[int]:
    """Hashed word n-gram shingles on normalized text (stopwords kept)."""
    toks = tokens(text, keep_stopwords=True)
    if len(toks) < size:
        return {hash(" ".join(toks))} if toks else set()
    return {hash(" ".join(toks[i : i + size])) for i in range(len(toks) - size + 1)}


def truncate(text: str, max_chars: int) -> str:
    """Cut text at a word boundary and add an ellipsis."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut + " […]"


def unique(items: Iterable[str]) -> list[str]:
    """Order-preserving deduplication."""
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out
