"""`DocContext`: read-only query API over a built collection, for the diagnostic tool.

Typical diagnostic questions it answers:

- *Where is the answer in the corpus?*          `search`, `find_evidence` (LLM), `outline`
- *Which section does this retrieved chunk come from?*   `locate_chunk(s)`
- *What else is needed to answer (refs, conditions, definitions)?*   `related`, `expand`, `glossary`
- *Why did retrieval miss it (vocabulary gap)?*  `term_gap`, `unknown_terms`, `terms`
- *What do the pages actually show (tables, scans)?*  `ask_pages` (VLM)
- *Give me something to paste into a prompt.*    `format_sections`, `outline_text`
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter, defaultdict
from collections.abc import Coroutine, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import networkx as nx
from pydantic import BaseModel

from doc_context.collection.store import CollectionStore
from doc_context.graph.build import graph_from_json
from doc_context.models import (
    ChunkLocation,
    DocumentInfo,
    Evidence,
    EvidenceItem,
    Link,
    SearchHit,
    Section,
    SectionRef,
    TermGap,
)
from doc_context.text import contains_term, normalize, shingles, tokens, truncate, unique, words

if TYPE_CHECKING:
    from doc_context.core.config import Settings
    from doc_context.indexing.llm.protocol import LLMClient

_T = TypeVar("_T")

STRUCTURAL = frozenset({"contains", "next"})
# Ordering of non-structural relations when ranking links (higher first).
_RELATION_WEIGHT = {
    "depends_on": 1.0,
    "contradicts": 1.0,
    "supersedes": 0.95,
    "references": 0.9,
    "complements": 0.8,
    "duplicates": 0.7,
    "mentions_document": 0.5,
    "similar": 0.5,
}


class _EvidenceSelection(BaseModel):
    items: list[EvidenceItem]


def _run(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError("An event loop is running: use the async variant (a*) of this method.")


def _parse_pages(pages: str | int | Iterable[int]) -> list[int]:
    if isinstance(pages, int):
        return [pages]
    if isinstance(pages, str):
        out: list[int] = []
        for part in pages.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
        return sorted(set(out))
    return sorted(set(pages))


class _BM25:
    def __init__(self, docs: dict[str, list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = {sid: Counter(toks) for sid, toks in docs.items()}
        self.len = {sid: len(toks) for sid, toks in docs.items()}
        self.avg = (sum(self.len.values()) / len(self.len)) if self.len else 1.0
        df: Counter[str] = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.post: dict[str, list[str]] = defaultdict(list)
        for sid, c in self.tf.items():
            for t in c:
                self.post[t].append(sid)

    def score(self, query: list[str], allowed: set[str] | None = None) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for sid in self.post[t]:
                if allowed is not None and sid not in allowed:
                    continue
                f = self.tf[sid][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.len[sid] / (self.avg or 1.0))
                scores[sid] += idf * f * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])


class DocContext:
    """Query API over a collection built with `doc-context build`."""

    def __init__(
        self,
        collection_dir: str | Path,
        *,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = CollectionStore(collection_dir)
        if not (self.store.root / "manifest.json").exists():
            raise FileNotFoundError(f"No collection found at {self.store.root} (manifest.json missing)")
        self._llm = llm
        self._settings = settings
        self._docs = {d.doc_id: d for d in self.store.documents()}
        self._sections = {s.id: s for s in self.store.load_sections()}
        self._by_doc: dict[str, list[Section]] = defaultdict(list)
        for s in sorted(self._sections.values(), key=lambda s: (s.doc_id, s.order)):
            self._by_doc[s.doc_id].append(s)
        self._vocab = self.store.load_vocab() or {
            "df": {},
            "n_units": 1,
            "surface": {},
            "section_terms": {},
            "glossary": {},
            "defined_terms": {},
        }
        graph_data = self.store.load_graph()
        self.graph: nx.MultiDiGraph | None = graph_from_json(graph_data) if graph_data else None
        self._bm25: _BM25 | None = None
        self._shingle_index: dict[int, set[str]] | None = None
        self._shingle_counts: dict[str, int] = {}

    # ------------------------------------------------------------------ basics
    @property
    def settings(self) -> Settings:
        if self._settings is None:
            from doc_context.core.config import settings

            self._settings = settings
        return self._settings

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            from doc_context.indexing.llm.factory import get_default_client

            self._llm = get_default_client(self.settings)
        return self._llm

    def documents(self) -> list[DocumentInfo]:
        """All documents of the collection."""
        return list(self._docs.values())

    def document(self, doc_id: str) -> DocumentInfo:
        return self._docs[doc_id]

    def section(self, section_id: str) -> Section:
        """Full section (with text)."""
        return self._sections[section_id]

    def sections(self, doc_id: str | None = None) -> list[Section]:
        if doc_id is None:
            return [s for d in self._by_doc for s in self._by_doc[d]]
        return list(self._by_doc.get(doc_id, []))

    def ref(self, section_id: str) -> SectionRef:
        """Compact view of a section (no text)."""
        s = self._sections[section_id]
        doc = self._docs.get(s.doc_id)
        doc_title = doc.title if doc else s.doc_id
        path = (
            " > ".join([doc_title, *s.path])
            if not s.path or s.path[0] != doc_title
            else " > ".join(s.path)
        )
        pages = f"{s.start_page}" if s.start_page == s.end_page else f"{s.start_page}-{s.end_page}"
        return SectionRef(
            id=s.id, doc_id=s.doc_id, title=s.title, path=path, pages=pages, summary=s.summary
        )

    def ancestors(self, section_id: str) -> list[SectionRef]:
        out: list[SectionRef] = []
        cur = self._sections[section_id]
        while cur.parent_id:
            cur = self._sections[cur.parent_id]
            out.append(self.ref(cur.id))
        return list(reversed(out))

    def children(self, section_id: str) -> list[SectionRef]:
        return [self.ref(c) for c in self._sections[section_id].children]

    def section_text(self, section_id: str, *, own: bool = False, max_chars: int | None = None) -> str:
        """Text of a section; `own=True` excludes its subsections."""
        s = self._sections[section_id]
        text = s.own_text if own else s.text
        return truncate(text, max_chars) if max_chars else text

    def page_text(self, doc_id: str, pages: str | int | Iterable[int]) -> dict[int, str]:
        """Raw text of pages ("3", "5-7", "3,8" or ints), 1-based."""
        wanted = set(_parse_pages(pages))
        return {p["page"]: p["text"] for p in self.store.load_pages(doc_id) if p["page"] in wanted}

    # ----------------------------------------------------------------- outline
    def outline(
        self, doc_id: str, *, max_depth: int | None = None, summaries: bool = True
    ) -> list[dict[str, Any]]:
        """Nested table of contents of a document (ids, titles, pages, summaries)."""

        def node(s: Section) -> dict[str, Any]:
            d: dict[str, Any] = {"id": s.id, "title": s.title, "pages": self.ref(s.id).pages}
            if summaries and s.summary:
                d["summary"] = s.summary
            if s.children and (max_depth is None or s.level < max_depth):
                d["children"] = [node(self._sections[c]) for c in s.children]
            return d

        return [node(s) for s in self._by_doc.get(doc_id, []) if s.parent_id is None]

    def outline_text(self, doc_id: str, *, max_depth: int | None = None, summaries: bool = False) -> str:
        """Indented text outline, compact enough to paste in a prompt."""
        lines = [f"# {self._docs[doc_id].title} ({doc_id})"]
        for s in self._by_doc.get(doc_id, []):
            if max_depth is not None and s.level > max_depth:
                continue
            line = f"{'  ' * s.level}- [{s.id}] {s.title} (p.{self.ref(s.id).pages})"
            if summaries and s.summary:
                line += f" — {truncate(s.summary, 200)}"
            lines.append(line)
        return "\n".join(lines)

    # ------------------------------------------------------------------ search
    def _index(self) -> _BM25:
        if self._bm25 is None:
            docs = {
                s.id: tokens(s.title) * 3 + tokens(s.summary or "") + tokens(s.own_text)
                for s in self._sections.values()
            }
            self._bm25 = _BM25(docs)
        return self._bm25

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        doc_ids: Iterable[str] | None = None,
        leaves_only: bool = False,
    ) -> list[SearchHit]:
        """Lexical (BM25) search over sections: title x3 + summary + own text."""
        allowed: set[str] | None = None
        if doc_ids is not None or leaves_only:
            ids = set(doc_ids) if doc_ids is not None else None
            allowed = {
                s.id
                for s in self._sections.values()
                if (ids is None or s.doc_id in ids) and (not leaves_only or not s.children)
            }
        hits = self._index().score(tokens(query), allowed)[:k]
        return [
            SearchHit(section=self.ref(sid), score=round(score, 3), snippet=self._snippet(sid, query))
            for sid, score in hits
        ]

    def _snippet(self, section_id: str, query: str, width: int = 240) -> str:
        s = self._sections[section_id]
        text = s.own_text or s.text
        qk = set(tokens(query))
        best, best_hits = 0, -1
        for m in re.finditer(r"[^.!?\n]+[.!?\n]?", text):
            hits = len(qk & set(tokens(m.group(0))))
            if hits > best_hits:
                best, best_hits = m.start(), hits
        return truncate(text[best : best + width * 2].replace("\n", " ").strip(), width)

    # ------------------------------------------------------- chunk -> section
    def _shingles(self) -> dict[int, set[str]]:
        if self._shingle_index is None:
            index: dict[int, set[str]] = defaultdict(set)
            for s in self._sections.values():
                # chunks come from PDF extraction: also match the raw text of VLM pages
                sh = shingles(s.own_text) | (shingles(s.raw_own_text) if s.raw_own_text else set())
                self._shingle_counts[s.id] = len(sh)
                for h in sh:
                    index[h].add(s.id)
            self._shingle_index = index
        return self._shingle_index

    def locate_chunk(
        self, chunk_text: str, *, k: int = 3, doc_id: str | None = None, min_score: float = 0.3
    ) -> list[ChunkLocation]:
        """Sections a retrieved chunk comes from.

        Uses the share of the chunk's 5-word shingles found in each section's own text
        (robust to whitespace/case/accents). Falls back to BM25 when nothing matches well.
        A chunk spanning two sections returns both, with their share.
        """
        sh = shingles(chunk_text)
        index = self._shingles()
        counts: Counter[str] = Counter()
        for h in sh:
            for sid in index.get(h, ()):
                if doc_id is None or self._sections[sid].doc_id == doc_id:
                    counts[sid] += 1
        out = [
            ChunkLocation(section=self.ref(sid), score=round(c / len(sh), 3), method="shingles")
            for sid, c in counts.most_common(k)
            if sh and c / len(sh) >= min_score / 3
        ]
        if out and out[0].score >= min_score:
            return out
        hits = self.search(chunk_text, k=k, doc_ids=[doc_id] if doc_id else None)
        top = hits[0].score if hits else 1.0
        return [
            ChunkLocation(section=h.section, score=round(h.score / top, 3), method="bm25") for h in hits
        ]

    def locate_chunks(self, chunks: Iterable[str], **kwargs: Any) -> list[list[ChunkLocation]]:  # noqa: ANN401
        return [self.locate_chunk(c, **kwargs) for c in chunks]

    # ------------------------------------------------------------------- graph
    def links(
        self,
        section_id: str,
        *,
        relations: Iterable[str] | None = None,
        include_structure: bool = False,
    ) -> list[Link]:
        """All graph edges touching a section, both directions."""
        if self.graph is None or section_id not in self.graph:
            return []
        wanted = set(relations) if relations is not None else None
        out: list[Link] = []

        def keep(rel: str) -> bool:
            if wanted is not None:
                return rel in wanted
            return include_structure or rel not in STRUCTURAL

        for _, v, attrs in self.graph.out_edges(section_id, data=True):
            if keep(attrs.get("relation", "")):
                out.append(self._link(attrs, "out", v))
        for u, _, attrs in self.graph.in_edges(section_id, data=True):
            if keep(attrs.get("relation", "")):
                out.append(self._link(attrs, "in", u))
        return out

    def _link(self, attrs: dict[str, Any], direction: str, other: str) -> Link:
        extra = {k: v for k, v in attrs.items() if k != "relation"}
        if other.startswith("doc:"):
            return Link(
                relation=attrs["relation"], direction=direction, other_doc_id=other[4:], attrs=extra
            )
        return Link(relation=attrs["relation"], direction=direction, other=self.ref(other), attrs=extra)

    @staticmethod
    def _strength(link: Link) -> float:
        w = _RELATION_WEIGHT.get(link.relation, 0.4)
        conf = link.attrs.get("confidence", link.attrs.get("score", 1.0))
        return w * float(conf if conf is not None else 1.0)

    def related(self, section_id: str, *, k: int = 10, min_strength: float = 0.0) -> list[Link]:
        """Non-structural links (references, typed relations, similarity), strongest first."""
        links = [
            link
            for link in self.links(section_id)
            if link.other is not None and self._strength(link) >= min_strength
        ]
        links.sort(key=self._strength, reverse=True)
        best: dict[str, Link] = {}
        for link in links:
            assert link.other is not None
            best.setdefault(link.other.id, link)
        return list(best.values())[:k]

    def expand(
        self,
        section_ids: Iterable[str],
        *,
        hops: int = 1,
        relations: Iterable[str] | None = None,
        min_strength: float = 0.3,
        include_parents: bool = False,
    ) -> list[SectionRef]:
        """Neighbourhood of a set of sections: what else may be needed to answer."""
        seeds = list(section_ids)
        seen = set(seeds)
        frontier = list(seeds)
        wanted = set(relations) if relations is not None else None
        result: list[str] = []
        for _ in range(hops):
            nxt: list[str] = []
            for sid in frontier:
                for link in self.related(sid, k=50, min_strength=min_strength):
                    if wanted is not None and link.relation not in wanted:
                        continue
                    assert link.other is not None
                    if link.other.id not in seen:
                        seen.add(link.other.id)
                        nxt.append(link.other.id)
                        result.append(link.other.id)
                if include_parents and self._sections[sid].parent_id:
                    pid = self._sections[sid].parent_id
                    assert pid is not None
                    if pid not in seen:
                        seen.add(pid)
                        result.append(pid)
            frontier = nxt
        return [self.ref(s) for s in result]

    def path(self, source_id: str, target_id: str) -> list[SectionRef]:
        """Shortest connection between two sections (any relation, undirected)."""
        if self.graph is None:
            return []
        try:
            ids = nx.shortest_path(self.graph.to_undirected(as_view=True), source_id, target_id)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
        return [self.ref(i) for i in ids if not i.startswith("doc:")]

    # -------------------------------------------------------------- vocabulary
    def terms(self, section_id: str, *, k: int = 15) -> list[str]:
        """Discriminative terms of a section (tf-idf vs the whole corpus), best first."""
        return [t[0] for t in self._vocab["section_terms"].get(section_id, [])[:k]]

    def glossary(self, acronym: str | None = None) -> dict[str, Any]:
        """Acronyms of the corpus: expansions, where defined, where used."""
        gl = self._vocab["glossary"]
        if acronym is None:
            return gl
        return gl.get(acronym) or gl.get(acronym.upper()) or {}

    def defined_terms(self) -> dict[str, list[str]]:
        """Terms explicitly defined in the corpus ("« X » désigne ...") -> section ids."""
        return self._vocab["defined_terms"]

    def acronyms_in(self, text: str) -> dict[str, list[str]]:
        """Known acronyms appearing in `text`, with their expansions."""
        gl = self._vocab["glossary"]
        found = {w for w in words(text) if w in gl or w.upper() in gl}
        return {a: list(gl.get(a, gl.get(a.upper(), {})).get("expansions", {})) for a in sorted(found)}

    def unknown_terms(self, query: str) -> list[str]:
        """Query words that never occur in the corpus (vocabulary mismatch for retrieval)."""
        df = self._vocab["df"]
        out = []
        for w in words(query):
            key = tokens(w)
            if key and not key[0].isdigit() and key[0] not in df:
                out.append(w)
        return unique(out)

    def term_gap(self, query: str, section_ids: Iterable[str], *, k: int = 15) -> TermGap:
        """Compare a (rewritten) query with the vocabulary of the sections it should retrieve.

        `missing_terms` are the best candidates to add to the query-rewriting prompt for
        this topic (exact corpus spelling, most discriminative first).
        """
        ids = list(section_ids)
        qkeys = set(tokens(query))
        agg: dict[str, tuple[float, str]] = {}
        for sid in ids:
            for surface, key, score in self._vocab["section_terms"].get(sid, []):
                if key not in agg or agg[key][0] < score:
                    agg[key] = (score, surface)
        ranked = sorted(agg.items(), key=lambda x: -x[1][0])
        missing = [s for key, (_, s) in ranked if not contains_term(qkeys, key)][:k]
        present = [s for key, (_, s) in ranked if contains_term(qkeys, key)][:k]

        target_text = " ".join(self._sections[s].text for s in ids if s in self._sections)
        target_norm, query_norm = normalize(target_text), normalize(query)
        target_words = set(words(target_text))
        query_words = {w.lower() for w in words(query)}
        hints: dict[str, list[str]] = {}
        for acr, entry in self._vocab["glossary"].items():
            expansions = list(entry.get("expansions", {}))
            in_target = acr in target_words or any(normalize(e) in target_norm for e in expansions)
            if not in_target:
                continue
            has_acr = acr.lower() in query_words
            has_exp = any(normalize(e) in query_norm for e in expansions)
            if not (has_acr and (has_exp or not expansions)):
                hints[acr] = expansions
        return TermGap(
            missing_terms=missing,
            present_terms=present,
            acronym_hints=dict(list(hints.items())[:15]),
            unknown_query_terms=self.unknown_terms(query),
        )

    # ------------------------------------------------------- LLM / VLM helpers
    async def afind_evidence(
        self,
        question: str,
        answer: str | None = None,
        *,
        k_candidates: int = 25,
        doc_ids: Iterable[str] | None = None,
    ) -> Evidence:
        """Locate the sections that hold the evidence for a question (LLM over candidates).

        Candidates = BM25 hits on question (+ expected answer) + their strongest graph
        neighbours, so a rule's exception or a definition elsewhere can be selected too.
        """
        from doc_context.indexing.prompts import render

        hits = self.search(f"{question} {answer or ''}", k=k_candidates, doc_ids=doc_ids)
        cand_ids = [h.section.id for h in hits]
        for h in hits[:5]:
            cand_ids += [
                link.other.id for link in self.related(h.section.id, k=3, min_strength=0.4) if link.other
            ]
        cand_ids = unique(cand_ids)
        candidates = [
            {
                "id": sid,
                "doc": self._docs[self._sections[sid].doc_id].title,
                "path": " > ".join(self._sections[sid].path),
                "pages": self.ref(sid).pages,
                "summary": truncate(self._sections[sid].summary or "", 200),
            }
            for sid in cand_ids
        ]
        excerpts = [
            {
                "id": h.section.id,
                "text": truncate(
                    self._sections[h.section.id].own_text or self._sections[h.section.id].text, 800
                ),
            }
            for h in hits[:6]
        ]
        prompt = render(
            "find_evidence.j2",
            question=question,
            answer=answer,
            candidates=candidates,
            excerpts=excerpts,
        )
        selection = await self.llm.acomplete_structured(
            [{"role": "user", "content": prompt}], _EvidenceSelection
        )
        items = [
            it for it in selection.items if it.section_id in self._sections and it.section_id in cand_ids
        ]
        return Evidence(question=question, sections=[self.ref(i.section_id) for i in items], items=items)

    def find_evidence(self, question: str, answer: str | None = None, **kwargs: Any) -> Evidence:  # noqa: ANN401
        return _run(self.afind_evidence(question, answer, **kwargs))

    async def aask_pages(
        self, doc_id: str, pages: str | int | Iterable[int], question: str, *, max_pages: int = 8
    ) -> str:
        """Ask the VLM a question on rendered page images (tables, figures, scans)."""
        from doc_context.indexing.llm.protocol import ContentPart, Message
        from doc_context.indexing.pdf.renderer import image_part, render_pages
        from doc_context.indexing.prompts import render

        doc = self._docs[doc_id]
        if not doc.source_pdf:
            raise ValueError(
                f"{doc_id}: source PDF not stored in the collection (copy_source_pdfs=false)"
            )
        page_list = _parse_pages(pages)[:max_pages]
        images = render_pages(
            self.store.root / doc.source_pdf, page_list, dpi=self.settings.pageindex_vision_dpi
        )
        content: list[ContentPart] = [
            {"type": "text", "text": render("vlm_answer.j2", question=question)}
        ]
        content.extend(image_part(images[p]) for p in page_list)
        messages: list[Message] = [{"role": "user", "content": content}]
        response = await self.llm.acomplete(messages)
        return response.content.strip()

    def ask_pages(
        self, doc_id: str, pages: str | int | Iterable[int], question: str, *, max_pages: int = 8
    ) -> str:
        return _run(self.aask_pages(doc_id, pages, question, max_pages=max_pages))

    async def aask_section(self, section_id: str, question: str, **kwargs: Any) -> str:  # noqa: ANN401
        s = self._sections[section_id]
        return await self.aask_pages(s.doc_id, range(s.start_page, s.end_page + 1), question, **kwargs)

    def ask_section(self, section_id: str, question: str, **kwargs: Any) -> str:  # noqa: ANN401
        return _run(self.aask_section(section_id, question, **kwargs))

    # --------------------------------------------------------- prompt helpers
    def format_sections(
        self,
        section_ids: Iterable[str],
        *,
        text: str = "own",
        max_chars: int = 1500,
        links: bool = True,
        terms: int = 0,
    ) -> str:
        """Markdown block describing sections, ready to inject into a diagnostic prompt.

        Args:
            section_ids: Sections to describe.
            text: "own" (without subsections), "full", or "none".
            max_chars: Truncation per section text.
            links: Include the strongest related sections.
            terms: Number of discriminative terms to list (0 = none).
        """
        blocks: list[str] = []
        for sid in section_ids:
            s, r = self._sections[sid], self.ref(sid)
            lines = [f"### [{sid}] {r.path} (p.{r.pages})"]
            if s.summary:
                lines.append(f"Summary: {s.summary}")
            if terms:
                lines.append("Key terms: " + ", ".join(self.terms(sid, k=terms)))
            if text != "none":
                body = s.own_text if text == "own" else s.text
                if body:
                    lines.append('"""\n' + truncate(body, max_chars) + '\n"""')
            if links:
                rel = self.related(sid, k=5, min_strength=0.3)
                if rel:
                    lines.append("Linked sections:")
                    for link in rel:
                        assert link.other is not None
                        arrow = "->" if link.direction == "out" else "<-"
                        why = (
                            link.attrs.get("label")
                            or link.attrs.get("rationale")
                            or ", ".join(link.attrs.get("shared_terms", []))
                        )
                        lines.append(
                            f"- {arrow} {link.relation} [{link.other.id}] {link.other.title}: {why}"
                        )
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def stats(self) -> dict[str, Any]:
        rel_counts: Counter[str] = Counter()
        if self.graph is not None:
            rel_counts.update(a.get("relation", "?") for _, _, a in self.graph.edges(data=True))
        return {
            "documents": len(self._docs),
            "sections": len(self._sections),
            "glossary_entries": len(self._vocab["glossary"]),
            "defined_terms": len(self._vocab["defined_terms"]),
            "edges": dict(rel_counts),
        }
