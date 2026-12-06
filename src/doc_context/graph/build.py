"""Assemble the section graph and serialize it.

Edge relations (all directed; ``similar`` is stored once per pair, read both ways):

- ``contains``   parent -> child (PageIndex hierarchy)
- ``next``       section -> next sibling (reading order)
- ``references`` A -> B when A's text cites B ("cf. article 12", "annexe B")
- ``mentions_document`` A -> ``doc:<doc_id>`` when A names another document
- ``similar``    lexical tf-idf similarity of own texts (cross-section, no ancestry)
- LLM relations (optional): ``depends_on``, ``complements``, ``contradicts``,
  ``supersedes``, ``duplicates`` (with confidence and rationale)
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

import networkx as nx
from loguru import logger

from doc_context.graph.references import find_document_mentions, resolve_references
from doc_context.vocab import section_vector

if TYPE_CHECKING:
    from doc_context.core.config import Settings
    from doc_context.models import DocumentInfo, Section

MIN_OWN_TEXT_FOR_SIMILARITY = 200


def _similarity_edges(
    sections: list[Section], vocab: dict[str, Any], top_k: int, min_score: float
) -> list[tuple[str, str, float, list[str]]]:
    """Top-k most similar sections per section (inverted index on top tf-idf terms)."""
    df, n_units = vocab["df"], vocab["n_units"]
    by_id = {s.id: s for s in sections}
    lineage: dict[str, set[str]] = {}
    for s in sections:
        anc, cur = set(), s
        while cur.parent_id:
            anc.add(cur.parent_id)
            cur = by_id[cur.parent_id]
        lineage[s.id] = anc

    vectors = {
        s.id: section_vector(s, df, n_units)
        for s in sections
        if len(s.own_text) >= MIN_OWN_TEXT_FOR_SIMILARITY
    }
    postings: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for sid, vec in vectors.items():
        for term, w in vec.items():
            postings[term].append((sid, w))

    edges: dict[tuple[str, str], tuple[float, list[str]]] = {}
    for sid, vec in vectors.items():
        scores: dict[str, float] = defaultdict(float)
        shared: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for term, w in vec.items():
            plist = postings[term]
            if len(plist) > 200:  # too common to discriminate
                continue
            for other, w2 in plist:
                if other != sid:
                    scores[other] += w * w2
                    shared[other].append((w * w2, term))
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        kept = 0
        for other, score in ranked:
            if score < min_score or kept >= top_k:
                break
            if other in lineage[sid] or sid in lineage[other]:
                continue
            a, b = sorted((sid, other))
            terms = [vocab["surface"].get(t, t) for _, t in sorted(shared[other], reverse=True)[:5]]
            if (a, b) not in edges or edges[(a, b)][0] < score:
                edges[(a, b)] = (score, terms)
            kept += 1
    return [(a, b, round(s, 3), t) for (a, b), (s, t) in edges.items()]


def build_graph(
    sections: list[Section],
    docs: list[DocumentInfo],
    vocab: dict[str, Any],
    settings: Settings,
) -> nx.MultiDiGraph:
    """Deterministic graph (no LLM). LLM relations are added by `add_llm_relations`."""
    g = nx.MultiDiGraph()
    for d in docs:
        g.add_node(f"doc:{d.doc_id}", kind="document", doc_id=d.doc_id, title=d.title)
    for s in sections:
        g.add_node(
            s.id,
            kind="section",
            doc_id=s.doc_id,
            title=s.title,
            level=s.level,
            start_page=s.start_page,
            end_page=s.end_page,
        )
        if s.parent_id is None:
            g.add_edge(f"doc:{s.doc_id}", s.id, key="contains", relation="contains")

    by_id = {s.id: s for s in sections}
    roots_by_doc: dict[str, list[str]] = defaultdict(list)
    for s in sections:
        siblings = by_id[s.parent_id].children if s.parent_id else None
        if s.parent_id is None:
            roots_by_doc[s.doc_id].append(s.id)
        else:
            g.add_edge(s.parent_id, s.id, key="contains", relation="contains")
        if siblings:
            idx = siblings.index(s.id)
            if idx + 1 < len(siblings):
                g.add_edge(s.id, siblings[idx + 1], key="next", relation="next")
    for roots in roots_by_doc.values():
        for a, b in zip(roots, roots[1:], strict=False):
            g.add_edge(a, b, key="next", relation="next")

    refs = resolve_references(sections, docs)
    for r in refs:
        g.add_edge(
            r.source,
            r.target,
            key="references",
            relation="references",
            label=r.label,
            snippet=r.snippet,
            cross_document=r.cross_document,
            confidence=r.confidence,
        )
    mentions = find_document_mentions(sections, docs)
    for sid, doc_id, alias in mentions:
        g.add_edge(
            sid, f"doc:{doc_id}", key="mentions_document", relation="mentions_document", alias=alias
        )

    sims = _similarity_edges(
        sections, vocab, settings.graph_similarity_top_k, settings.graph_similarity_min_score
    )
    for a, b, score, terms in sims:
        g.add_edge(
            a,
            b,
            key="similar",
            relation="similar",
            score=score,
            shared_terms=terms,
            cross_document=by_id[a].doc_id != by_id[b].doc_id,
        )
    logger.info(
        "graph: {} sections, {} references, {} document mentions, {} similarity links",
        len(sections),
        len(refs),
        len(mentions),
        len(sims),
    )
    return g


def graph_to_json(g: nx.MultiDiGraph) -> dict[str, Any]:
    return {
        "nodes": [{"id": n, **attrs} for n, attrs in g.nodes(data=True)],
        "edges": [{"source": u, "target": v, **attrs} for u, v, attrs in g.edges(data=True)],
    }


def graph_from_json(data: dict[str, Any]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for node in data.get("nodes", []):
        attrs = dict(node)
        g.add_node(attrs.pop("id"), **attrs)
    for edge in data.get("edges", []):
        attrs = dict(edge)
        u, v = attrs.pop("source"), attrs.pop("target")
        g.add_edge(u, v, key=attrs.get("relation"), **attrs)
    return g
