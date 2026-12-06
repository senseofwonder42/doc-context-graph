"""Index a folder of PDFs into a collection (PageIndex trees, page texts, derived files)."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import PyPDF2
from loguru import logger

from doc_context.collection.sections import flatten_structure
from doc_context.collection.store import CollectionStore, now_iso
from doc_context.indexing.llm.errors import safe_error
from doc_context.indexing.llm.protocol import ContentPart, LLMClient, Message
from doc_context.indexing.pdf.reader import Page
from doc_context.indexing.pdf.renderer import image_part, render_page
from doc_context.indexing.pipeline import apage_index
from doc_context.indexing.prompts import render
from doc_context.text import strip_accents

if TYPE_CHECKING:
    from collections.abc import Callable

    from doc_context.core.config import Settings
    from doc_context.models import Section


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_doc_id(path: Path, sha256: str) -> str:
    """Readable and stable: slug of the file name + content hash prefix."""
    slug = re.sub(r"[^a-z0-9]+", "-", strip_accents(path.stem).lower()).strip("-")[:40] or "doc"
    return f"{slug}-{sha256[:8]}"


@dataclass
class BuildReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)


async def _transcribe_page(llm: LLMClient, png: bytes) -> str:
    content: list[ContentPart] = [{"type": "text", "text": render("transcribe_page.j2")}]
    content.append(image_part(png))
    messages: list[Message] = [{"role": "user", "content": content}]
    response = await llm.acomplete(messages)
    return response.content.strip()


async def extract_pages(
    pdf: Path,
    *,
    llm: LLMClient,
    settings: Settings,
) -> tuple[list[str], list[str], list[int]]:
    """Text of every page, possibly transcribed by the VLM.

    Modes (``settings.vlm_transcribe_pages``):

    - ``off``: text extracted from the PDF only;
    - ``empty``: pages with less than ``vlm_transcribe_min_chars`` extracted characters
      (scans) are transcribed by the VLM;
    - ``all``: every page is transcribed by the VLM (tables, figures, mixed layouts).

    A page whose transcription fails or comes back empty keeps its extracted text.
    Pages are rendered one at a time, so memory stays flat on long documents.

    Returns:
        (page texts used downstream, page texts extracted from the PDF,
         1-based indices of VLM-transcribed pages)
    """
    with pdf.open("rb") as f:
        reader = PyPDF2.PdfReader(f)
        pdf_texts = [page.extract_text() or "" for page in reader.pages]
    texts = list(pdf_texts)

    mode = settings.vlm_transcribe_pages
    if mode == "off":
        return texts, pdf_texts, []
    if mode == "all":
        targets = list(range(1, len(texts) + 1))
    else:
        targets = [
            i + 1 for i, t in enumerate(texts) if len(t.strip()) < settings.vlm_transcribe_min_chars
        ]
    if not targets:
        return texts, pdf_texts, []

    logger.info("{}: transcribing {}/{} page(s) with the VLM", pdf.name, len(targets), len(texts))
    sem = asyncio.Semaphore(max(1, settings.vlm_transcribe_concurrency))

    async def one(idx: int) -> tuple[int, str]:
        async with sem:
            # rendered in the event loop thread: PyMuPDF is not thread-safe
            png = render_page(pdf, idx, dpi=settings.pageindex_vision_dpi)
            return idx, await _transcribe_page(llm, png)

    done: list[int] = []
    failed = 0
    for result in await asyncio.gather(*(one(i) for i in targets), return_exceptions=True):
        if isinstance(result, BaseException):
            failed += 1
            logger.warning("{}: VLM transcription failed: {}", pdf.name, safe_error(result))
            continue
        idx, text = result
        if text:
            texts[idx - 1] = text
            done.append(idx)
    if failed:
        logger.warning("{}: {} page(s) kept their extracted text after VLM failure", pdf.name, failed)
    return texts, pdf_texts, sorted(done)


async def index_document(
    pdf: Path,
    *,
    store: CollectionStore,
    llm: LLMClient,
    settings: Settings,
    sha256: str,
    doc_id: str,
) -> None:
    """Run PageIndex (with VLM fallbacks) on one PDF and persist the results."""
    texts, pdf_texts, transcribed = await extract_pages(pdf, llm=llm, settings=settings)
    pages = [Page(text=t, token_length=llm.count_tokens(t)) for t in texts]
    # Summaries are what the diagnostic agent reads in outlines: force them on.
    run_settings = settings.model_copy(
        update={"pageindex_add_node_summary": True, "pageindex_add_node_id": True}
    )
    result = await apage_index(pdf, llm=llm, settings=run_settings, pages=pages)

    store.save_structure(doc_id, result)
    store.save_pages(
        doc_id,
        [
            # pdf_text is kept for VLM pages: the RAG's chunks come from PDF extraction,
            # so chunk location must also match against it.
            {"page": i + 1, "text": t, "source": "vlm", "pdf_text": pdf_texts[i]}
            if (i + 1) in transcribed
            else {"page": i + 1, "text": t, "source": "pdf"}
            for i, t in enumerate(texts)
        ],
    )
    source_rel: str | None = None
    if settings.copy_source_pdfs:
        target = store.doc_dir(doc_id) / "source.pdf"
        shutil.copyfile(pdf, target)
        source_rel = target.relative_to(store.root).as_posix()

    structure = result.get("structure", [])
    title = pdf.stem
    if len(structure) == 1 and structure[0].get("title"):
        title = str(structure[0]["title"])

    from doc_context.models import DocumentInfo

    store.upsert_document(
        DocumentInfo(
            doc_id=doc_id,
            file_name=pdf.name,
            title=title,
            sha256=sha256,
            page_count=len(texts),
            description=result.get("doc_description"),
            source_pdf=source_rel,
            indexed_at=now_iso(),
            model=llm.model,
            transcribed_pages=transcribed,
        )
    )


async def build_collection(
    pdfs: list[Path],
    *,
    store: CollectionStore,
    llm: LLMClient,
    settings: Settings,
    force: bool = False,
    prune: bool = False,
    on_progress: Callable[[str, str], None] | None = None,
) -> BuildReport:
    """Index PDFs into the collection. Unchanged documents (same content hash) are skipped.

    Args:
        pdfs: PDF files to index.
        store: Target collection.
        llm: LLM client (must support vision if VLM features are enabled).
        settings: Configuration.
        force: Re-index even if the document is already indexed.
        prune: Remove documents of the collection that are not in `pdfs`.
        on_progress: Optional callback(file_name, status).
    """
    report = BuildReport()
    known = store.load_manifest()["documents"]
    wanted: dict[str, tuple[Path, str]] = {}
    for pdf in pdfs:
        sha = file_sha256(pdf)
        wanted[make_doc_id(pdf, sha)] = (pdf, sha)

    if prune:
        for doc_id in list(known):
            if doc_id not in wanted:
                store.remove_document(doc_id)
                shutil.rmtree(store.doc_dir(doc_id), ignore_errors=True)
                report.removed.append(doc_id)

    sem = asyncio.Semaphore(max(1, settings.index_concurrency))

    async def run(doc_id: str, pdf: Path, sha: str) -> None:
        if not force and doc_id in known and store.has_document(doc_id):
            report.skipped.append(doc_id)
            if on_progress:
                on_progress(pdf.name, "skipped")
            return
        async with sem:
            if on_progress:
                on_progress(pdf.name, "indexing")
            try:
                await index_document(
                    pdf, store=store, llm=llm, settings=settings, sha256=sha, doc_id=doc_id
                )
            except Exception as exc:  # noqa: BLE001
                # never log the exception text: it may echo document content
                logger.error("indexing failed for {}: {}", pdf.name, safe_error(exc))
                report.failed[doc_id] = safe_error(exc)
                if on_progress:
                    on_progress(pdf.name, "failed")
                return
        report.indexed.append(doc_id)
        if on_progress:
            on_progress(pdf.name, "done")

    await asyncio.gather(*(run(doc_id, pdf, sha) for doc_id, (pdf, sha) in wanted.items()))
    return report


def build_sections(store: CollectionStore) -> list[Section]:
    """Flatten every indexed document into sections and persist `sections.jsonl`."""
    sections: list[Section] = []
    for doc in store.documents():
        if not store.has_document(doc.doc_id):
            continue
        structure = store.load_structure(doc.doc_id).get("structure", [])
        page_records = store.load_pages(doc.doc_id)
        pages = [p["text"] for p in page_records]
        doc_sections = flatten_structure(doc.doc_id, structure, pages)
        if any("pdf_text" in p for p in page_records):
            # Same tree sliced on the PDF-extracted text: section ids depend only on the
            # tree, so both slicings align one to one.
            raw_pages = [p.get("pdf_text", p["text"]) for p in page_records]
            raw = flatten_structure(doc.doc_id, structure, raw_pages)
            for sec, raw_sec in zip(doc_sections, raw, strict=True):
                sec.raw_own_text = raw_sec.own_text
        sections.extend(doc_sections)
    store.save_sections(sections)
    return sections
