"""End-to-end build: index PDFs, then derive sections, vocabulary and graph."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from doc_context.collection.builder import BuildReport, build_collection, build_sections
from doc_context.collection.store import CollectionStore
from doc_context.graph.build import build_graph, graph_to_json
from doc_context.vocab import build_vocab

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from doc_context.core.config import Settings
    from doc_context.indexing.llm.protocol import LLMClient


async def derive(
    store: CollectionStore,
    *,
    settings: Settings,
    graph: bool = True,
    llm: LLMClient | None = None,
    llm_relations: bool | None = None,
) -> dict[str, int]:
    """(Re)compute sections.jsonl, vocab.json and graph.json from indexed documents.

    Cheap and deterministic except for the optional LLM relation typing.
    """
    sections = build_sections(store)
    pages_by_doc = {
        d.doc_id: [p["text"] for p in store.load_pages(d.doc_id)]
        for d in store.documents()
        if store.has_document(d.doc_id)
    }
    vocab = build_vocab(sections, pages_by_doc)
    store.save_vocab(vocab)
    stats = {
        "documents": len(pages_by_doc),
        "sections": len(sections),
        "glossary": len(vocab["glossary"]),
    }
    if not graph:
        return stats

    g = build_graph(sections, store.documents(), vocab, settings)
    use_llm = settings.graph_llm_relations if llm_relations is None else llm_relations
    if use_llm:
        if llm is None:
            raise ValueError("llm_relations requires an LLM client")
        from doc_context.graph.llm_relations import add_llm_relations

        stats["llm_links"] = await add_llm_relations(
            g, {s.id: s for s in sections}, llm=llm, settings=settings
        )
    store.save_graph(graph_to_json(g))
    stats["edges"] = g.number_of_edges()
    return stats


async def build(
    pdfs: list[Path],
    collection_dir: Path,
    *,
    llm: LLMClient,
    settings: Settings,
    force: bool = False,
    prune: bool = False,
    graph: bool = True,
    llm_relations: bool | None = None,
    on_progress: Callable[[str, str], None] | None = None,
) -> tuple[BuildReport, dict[str, int]]:
    """Index `pdfs` into `collection_dir` (incremental) and rebuild derived files."""
    store = CollectionStore(collection_dir)
    report = await build_collection(
        pdfs, store=store, llm=llm, settings=settings, force=force, prune=prune, on_progress=on_progress
    )
    logger.info(
        "indexing: {} indexed, {} skipped, {} failed",
        len(report.indexed),
        len(report.skipped),
        len(report.failed),
    )
    stats = await derive(store, settings=settings, graph=graph, llm=llm, llm_relations=llm_relations)
    return report, stats
