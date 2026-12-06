"""Optional LLM typing of candidate links (references + similarity) between sections."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

import networkx as nx
from loguru import logger
from pydantic import BaseModel, Field

from doc_context.indexing.llm.errors import safe_error
from doc_context.indexing.prompts import render
from doc_context.text import truncate

if TYPE_CHECKING:
    from doc_context.core.config import Settings
    from doc_context.indexing.llm.protocol import LLMClient, Message
    from doc_context.models import Section

LLM_RELATIONS = ("depends_on", "complements", "contradicts", "supersedes", "duplicates")


class RelationJudgment(BaseModel):
    relation: Literal[
        "depends_on",
        "complements",
        "contradicts",
        "supersedes",
        "superseded_by",
        "duplicates",
        "unrelated",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


def candidate_pairs(g: nx.MultiDiGraph, max_pairs: int) -> list[tuple[str, str, str]]:
    """(a, b, reason): references first (most reliable), then similarity by score."""
    seen: set[frozenset[str]] = set()
    refs, sims = [], []
    for u, v, attrs in g.edges(data=True):
        rel = attrs.get("relation")
        pair = frozenset((u, v))
        if pair in seen or rel not in ("references", "similar"):
            continue
        seen.add(pair)
        if rel == "references":
            refs.append((u, v, f"A cites B ({attrs.get('label')!s})"))
        else:
            terms = ", ".join(attrs.get("shared_terms", []))
            sims.append((attrs.get("score", 0.0), u, v, f"lexical similarity, shared terms: {terms}"))
    sims.sort(key=lambda x: -x[0])
    pairs = refs + [(u, v, r) for _, u, v, r in sims]
    return pairs[:max_pairs]


async def add_llm_relations(
    g: nx.MultiDiGraph,
    sections: dict[str, Section],
    *,
    llm: LLMClient,
    settings: Settings,
) -> int:
    """Classify candidate pairs with the LLM and add typed edges. Returns edges added."""
    pairs = candidate_pairs(g, settings.graph_llm_max_pairs)
    sem = asyncio.Semaphore(max(1, settings.graph_llm_concurrency))

    def ref(s: Section) -> str:
        return f"{s.doc_id}, p.{s.start_page}-{s.end_page}"

    async def judge(a: str, b: str, reason: str) -> tuple[str, str, RelationJudgment] | None:
        sa, sb = sections[a], sections[b]
        prompt = render(
            "classify_relation.j2",
            a_ref=ref(sa),
            a_path=" > ".join(sa.path),
            a_summary=sa.summary or "",
            a_text=truncate(sa.own_text or sa.text, 1500),
            b_ref=ref(sb),
            b_path=" > ".join(sb.path),
            b_summary=sb.summary or "",
            b_text=truncate(sb.own_text or sb.text, 1500),
            reason=reason,
        )
        messages: list[Message] = [{"role": "user", "content": prompt}]
        async with sem:
            try:
                result = await llm.acomplete_structured(messages, RelationJudgment)
            except Exception as exc:  # noqa: BLE001
                logger.warning("relation classification failed for {} / {}: {}", a, b, safe_error(exc))
                return None
        return a, b, result

    results = await asyncio.gather(*(judge(a, b, r) for a, b, r in pairs))
    added = 0
    for item in results:
        if item is None:
            continue
        a, b, j = item
        if j.relation == "unrelated":
            continue
        rel, src, dst = j.relation, a, b
        if rel == "superseded_by":
            rel, src, dst = "supersedes", b, a
        g.add_edge(
            src,
            dst,
            key=rel,
            relation=rel,
            origin="llm",
            confidence=j.confidence,
            rationale=j.rationale,
            cross_document=sections[src].doc_id != sections[dst].doc_id,
        )
        added += 1
    logger.info("llm relations: {} pairs judged, {} typed links added", len(pairs), added)
    return added
