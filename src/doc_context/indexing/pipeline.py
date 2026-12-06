from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from loguru import logger

from doc_context.indexing.llm.protocol import LLMClient
from doc_context.indexing.observability import observe
from doc_context.indexing.pdf.reader import (
    Page,
    PdfSource,
    get_pdf_name,
)
from doc_context.indexing.tree.builder import (
    add_node_text,
    tree_parser,
    write_node_id,
)
from doc_context.indexing.tree.summaries import (
    generate_doc_description,
    generate_summaries_for_structure,
    remove_structure_text,
)

if TYPE_CHECKING:
    from doc_context.core.config import Settings

_KEY_ORDER = [
    "title",
    "node_id",
    "start_index",
    "end_index",
    "summary",
    "text",
    "nodes",
]

_Tree = dict[str, Any] | list[Any]


def _format_structure(structure: _Tree, *, order: list[str]) -> _Tree:
    """Reorder dict keys recursively and remove empty node lists.

    Args:
        structure: Tree dict or list to format.
        order: Desired key ordering.

    Returns:
        Reformatted tree with keys in specified order and no empty 'nodes'.
    """
    if isinstance(structure, dict):
        if "nodes" in structure:
            structure["nodes"] = _format_structure(structure["nodes"], order=order)
        if not structure.get("nodes"):
            structure.pop("nodes", None)
        return {k: structure[k] for k in order if k in structure}
    if isinstance(structure, list):
        return [_format_structure(item, order=order) for item in structure]
    return structure


@observe(name="page_index_builder")
async def apage_index(
    source: PdfSource,
    *,
    llm: LLMClient,
    settings: Settings | None = None,
    pages: list[Page] | None = None,
) -> dict[str, Any]:
    """Build the hierarchical page index tree for a PDF document.

    Main async entry point that orchestrates reading pages, parsing the tree,
    adding node IDs, summaries, and descriptions based on settings.

    Args:
        source: PDF source (file path, Path object, or BytesIO).
        llm: LLM client for extraction and verification.
        settings: Configuration settings for the pipeline.
        pages: Pre-extracted pages (e.g. with VLM transcription of scanned pages).
            When None, pages are read from `source` with PyPDF2.

    Returns:
        Dict with 'doc_name', 'structure', and optionally 'doc_description'.
    """
    from doc_context.indexing.pdf.reader import read_pages

    if settings is None:
        from doc_context.core.config import settings as _default_settings

        settings = _default_settings

    if pages is None:
        pages = read_pages(source, llm=llm, parser="PyPDF2")
    logger.info(
        "page_index: {} pages, {} tokens total",
        len(pages),
        sum(p.token_length for p in pages),
    )

    structure = await tree_parser(pages, llm=llm, settings=settings, source=source)

    if settings.pageindex_add_node_id:
        write_node_id(structure)

    if settings.pageindex_add_node_summary:
        add_node_text(structure, pages)
        await generate_summaries_for_structure(structure, llm=llm)
        if not settings.pageindex_add_node_text:
            remove_structure_text(structure)
    elif settings.pageindex_add_node_text:
        add_node_text(structure, pages)

    result: dict[str, Any] = {
        "doc_name": get_pdf_name(source),
        "structure": _format_structure(structure, order=_KEY_ORDER),
    }

    if settings.pageindex_add_doc_description and settings.pageindex_add_node_summary:
        result["doc_description"] = generate_doc_description(structure, llm=llm)

    return result


def page_index(
    source: PdfSource,
    *,
    llm: LLMClient,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Index a PDF and return a structured hierarchical tree.

    Synchronous entry point that wraps the async _build() pipeline. Reads
    pages, detects and verifies table of contents, builds the tree structure,
    and optionally adds node IDs, summaries, and descriptions.

    Args:
        source: PDF source (file path, Path object, or BytesIO).
        llm: LLM client for extraction and verification.
        settings: Pipeline configuration; uses default Settings if None.

    Returns:
        Dict with 'doc_name', 'structure', and optionally 'doc_description'.
    """
    return asyncio.run(apage_index(source, llm=llm, settings=settings))
