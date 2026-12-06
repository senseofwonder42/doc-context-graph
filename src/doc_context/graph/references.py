"""Explicit cross-references ("cf. article 12", "voir annexe B", "section 2.3")."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from doc_context.models import DocumentInfo, Section
from doc_context.text import normalize

_KIND = {
    "article": "article",
    "articles": "article",
    "art": "article",
    "annexe": "annexe",
    "annexes": "annexe",
    "annex": "annexe",
    "annexure": "annexe",
    "appendix": "annexe",
    "appendices": "annexe",
    "chapitre": "chapitre",
    "chapitres": "chapitre",
    "chapter": "chapitre",
    "chapters": "chapitre",
    "partie": "partie",
    "parties": "partie",
    "part": "partie",
    "parts": "partie",
    "titre": "titre",
    "titres": "titre",
    "title": "titre",
    "section": "num",
    "sections": "num",
    "paragraphe": "num",
    "paragraphes": "num",
    "paragraph": "num",
    "point": "num",
    "points": "num",
    "§": "num",
    "clause": "num",
    "clauses": "num",
}
_NUM = r"(?:\d+(?:\.\d+)*[a-z]?|[IVXLC]+\b|[A-Z]\b)"
_REF_RE = re.compile(
    r"(?<![\w])(articles?|art\.|annexes?|annex|annexure|appendix|appendices|chapitres?|chapters?|"
    r"parties|partie|parts?|titres?|sections?|paragraphes?|paragraph|points?|clauses?|§)"
    rf"\s*(?:n[°o]\s*)?({_NUM}(?:\s*(?:,|et|and|ou|or|à|to|-)\s*{_NUM})*)",
    re.IGNORECASE,
)
_TITLE_LABEL_RE = re.compile(
    r"^\s*(articles?|art\.|annexes?|annex|appendix|chapitre|chapter|partie|part|titre|title|section|§)"
    rf"\s*(?:n[°o]\s*)?({_NUM})",
    re.IGNORECASE,
)
_TITLE_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)+|\d+)[\s.)-]")
_SPLIT_NUM_RE = re.compile(_NUM)


def _norm_num(num: str) -> str:
    return num.strip().rstrip(".").lower()


def title_labels(title: str) -> set[tuple[str, str]]:
    """Labels a section can be referred to by, from its title ("Article 12 - ..." -> article/12)."""
    labels: set[tuple[str, str]] = set()
    m = _TITLE_LABEL_RE.match(title)
    if m:
        kind = _KIND.get(m.group(1).lower().rstrip("."), "num")
        labels.add((kind, _norm_num(m.group(2))))
        if kind != "num" and "." in m.group(2):
            labels.add(("num", _norm_num(m.group(2))))
    m2 = _TITLE_NUM_RE.match(title)
    if m2:
        labels.add(("num", _norm_num(m2.group(1))))
        if "." not in m2.group(1):
            # "12. Résiliation" is often cited as "article 12" in contracts
            labels.add(("article", _norm_num(m2.group(1))))
    return labels


@dataclass(frozen=True)
class RefMention:
    kind: str
    num: str
    label: str  # as written
    start: int
    end: int


def find_references(text: str) -> list[RefMention]:
    out: list[RefMention] = []
    for m in _REF_RE.finditer(text):
        word = m.group(1).lower().rstrip(".")
        kind = _KIND.get(word, "num")
        nums = _SPLIT_NUM_RE.findall(m.group(2))
        for num in nums:
            # single letters only make sense for annexes ("annexe B")
            if len(num) == 1 and num.isalpha() and (kind != "annexe" or not num.isupper()):
                continue
            out.append(RefMention(kind, _norm_num(num), m.group(0), m.start(), m.end()))
    return out


def doc_aliases(doc: DocumentInfo) -> list[str]:
    """Names under which a document may be mentioned in another one."""
    cands = {normalize(doc.title), normalize(re.sub(r"[_-]+", " ", doc.file_name.rsplit(".", 1)[0]))}
    return [a for a in cands if len(a) >= 10 and " " in a]


@dataclass
class ResolvedRef:
    source: str
    target: str
    label: str
    snippet: str
    cross_document: bool
    confidence: float


def resolve_references(sections: list[Section], docs: list[DocumentInfo]) -> list[ResolvedRef]:
    """Map reference mentions in section own_text to target sections."""
    by_label: dict[tuple[str, str], list[Section]] = defaultdict(list)
    for s in sections:
        for label in title_labels(s.title):
            by_label[label].append(s)
    aliases = {d.doc_id: doc_aliases(d) for d in docs}
    by_id = {s.id: s for s in sections}

    def ancestors(s: Section) -> set[str]:
        out: set[str] = set()
        cur = s
        while cur.parent_id:
            out.add(cur.parent_id)
            cur = by_id[cur.parent_id]
        return out

    resolved: dict[tuple[str, str], ResolvedRef] = {}
    for s in sections:
        text = s.own_text
        if not text:
            continue
        skip = ancestors(s) | {s.id}
        for ref in find_references(text):
            cands = [c for c in by_label.get((ref.kind, ref.num), []) if c.id not in skip]
            if not cands:
                continue
            same = [c for c in cands if c.doc_id == s.doc_id]
            window = normalize(text[max(0, ref.start - 150) : ref.end + 150])
            named_docs = {
                d for d, als in aliases.items() if d != s.doc_id and any(a in window for a in als)
            }
            snippet = text[max(0, ref.start - 80) : ref.end + 80].replace("\n", " ").strip()
            targets: list[tuple[Section, float]] = []
            named = [c for c in cands if c.doc_id in named_docs]
            if named:
                targets = [(c, 0.9) for c in named]
            elif same:
                targets = [(c, 1.0 if len(same) == 1 else 0.6) for c in same]
            else:
                others = [c for c in cands if c.doc_id != s.doc_id]
                if len(others) <= 3:
                    targets = [(c, 0.3) for c in others]
            for target, conf in targets:
                key = (s.id, target.id)
                if key not in resolved or resolved[key].confidence < conf:
                    resolved[key] = ResolvedRef(
                        source=s.id,
                        target=target.id,
                        label=ref.label,
                        snippet=snippet,
                        cross_document=target.doc_id != s.doc_id,
                        confidence=conf,
                    )
    return list(resolved.values())


def find_document_mentions(
    sections: list[Section], docs: list[DocumentInfo]
) -> list[tuple[str, str, str]]:
    """(section id, mentioned doc id, alias) when a section names another document."""
    aliases = {d.doc_id: doc_aliases(d) for d in docs}
    out: list[tuple[str, str, str]] = []
    for s in sections:
        text = normalize(s.own_text)
        if not text:
            continue
        for doc_id, als in aliases.items():
            if doc_id == s.doc_id:
                continue
            for alias in als:
                if alias in text:
                    out.append((s.id, doc_id, alias))
                    break
    return out
