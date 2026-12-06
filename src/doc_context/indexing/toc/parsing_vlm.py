from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from doc_context.indexing.llm.errors import safe_error
from doc_context.indexing.llm.protocol import ContentPart, LLMClient
from doc_context.indexing.observability import observe
from doc_context.indexing.pdf.reader import PdfSource
from doc_context.indexing.pdf.renderer import image_part, render_pages
from doc_context.indexing.prompts import render
from doc_context.indexing.structured_responses import TocGeneratedResponse
from doc_context.indexing.toc.helpers import convert_physical_index_to_int


@observe(name="regenerate_path_c_range_vlm")
async def regenerate_path_c_range_vlm(
    source: PdfSource,
    start_page: int,
    end_page: int,
    *,
    structure_offset: str = "1",
    dpi: int = 144,
    max_images_per_call: int = 10,
    max_output_tokens: int | None = None,
    concurrency: int = 4,
    llm: LLMClient,
) -> list[dict[str, Any]]:
    """Re-extract TOC for pages [start_page, end_page] using VLM images.

    Returns a flat list in TocItem format (structure, title, physical_index as int).
    Called when text-based Path C verification falls below threshold.

    The page range is split into chunks of at most ``max_images_per_call`` images (some
    providers cap images per prompt). Chunks are independent, so they are sent
    concurrently (at most ``concurrency`` in flight; the LLM client may cap further) and
    their results are concatenated in page order. Each chunk's pages are rendered just
    before its call, so at most ``concurrency`` chunks of images are held in memory.
    A failed chunk is skipped (logged) instead of aborting the whole re-extraction.
    """
    if start_page > end_page:
        return []

    page_indices = list(range(start_page, end_page + 1))
    chunk_size = max(1, max_images_per_call)
    chunks = [page_indices[i : i + chunk_size] for i in range(0, len(page_indices), chunk_size)]
    logger.info(
        "regenerate_path_c_range_vlm: pages {}-{} in {} call(s) of up to {} image(s)",
        start_page,
        end_page,
        len(chunks),
        chunk_size,
    )
    sem = asyncio.Semaphore(max(1, concurrency))

    async def run_chunk(chunk: list[int]) -> TocGeneratedResponse:
        async with sem:
            # rendered in the event loop thread (PyMuPDF is not thread-safe)
            rendered = render_pages(source, chunk, dpi=dpi)
            prompt_text = render(
                "generate_toc_vlm_range.j2",
                start_page=chunk[0],
                num_images=len(chunk),
                structure_offset=structure_offset,
            )
            parts: list[ContentPart] = [{"type": "text", "text": prompt_text}]
            parts.extend(image_part(rendered[idx]) for idx in chunk if idx in rendered)
            del rendered
            return await llm.acomplete_structured(
                [{"role": "user", "content": parts}],
                TocGeneratedResponse,
                max_tokens=max_output_tokens,
            )

    results = await asyncio.gather(*(run_chunk(c) for c in chunks), return_exceptions=True)

    items: list[dict[str, Any]] = []
    failed = 0
    for chunk, result in zip(chunks, results, strict=True):
        if isinstance(result, BaseException):
            failed += 1
            logger.warning(
                "regenerate_path_c_range_vlm: pages {}-{} failed: {}",
                chunk[0],
                chunk[-1],
                safe_error(result),
            )
            continue
        for entry in result.items:
            physical_index = convert_physical_index_to_int(entry.physical_index)
            if physical_index is not None:
                items.append(
                    {
                        "structure": entry.structure,
                        "title": entry.title,
                        "physical_index": physical_index,
                    }
                )

    logger.info(
        "regenerate_path_c_range_vlm: extracted {} items ({} chunk(s) failed)", len(items), failed
    )
    return items
