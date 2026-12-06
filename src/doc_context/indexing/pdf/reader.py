"""PDF text extraction with PyMuPDF (the only PDF library of the project)."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pymupdf

from doc_context.indexing.llm.protocol import LLMClient

PdfSource = str | Path | BytesIO


@dataclass(frozen=True, slots=True)
class Page:
    """One page's extracted text and token count."""

    text: str
    token_length: int


def _sanitize_filename(filename: str, replacement: str = "-") -> str:
    """Replace forward slashes in filename with a safe replacement character."""
    return filename.replace("/", replacement)


def open_pdf(source: PdfSource) -> pymupdf.Document:
    """Open a PDF from a path or an in-memory buffer."""
    if isinstance(source, BytesIO):
        return pymupdf.open(stream=source.getvalue(), filetype="pdf")
    return pymupdf.open(str(source))


def get_pdf_name(source: PdfSource) -> str:
    """Best-effort filename for a PDF; reads metadata for BytesIO inputs."""
    if isinstance(source, (str, Path)):
        return Path(source).name
    with open_pdf(source) as doc:
        title = (doc.metadata or {}).get("title") or "Untitled"
    return _sanitize_filename(title)


def extract_page_texts(source: PdfSource) -> list[str]:
    """Text of every page, in the PDF content order.

    `sort=True` is deliberately not used: it sorts lines across the full page width and
    interleaves columns of multi-column layouts.
    """
    with open_pdf(source) as doc:
        return [page.get_text("text") for page in doc]


def read_pages(source: PdfSource, *, llm: LLMClient) -> list[Page]:
    """Extract text + token count for every page."""
    return [Page(text=t, token_length=llm.count_tokens(t)) for t in extract_page_texts(source)]


def get_text_of_pages(
    pages: list[Page],
    start_page: int,
    end_page: int,
    *,
    with_labels: bool = False,
) -> str:
    """Concatenate text of pages in `[start_page, end_page]` (1-indexed)."""
    parts: list[str] = []
    for page_num in range(start_page - 1, end_page):
        page_text = pages[page_num].text
        if with_labels:
            parts.append(
                f"<physical_index_{page_num + 1}>\n{page_text}\n<physical_index_{page_num + 1}>\n"
            )
        else:
            parts.append(page_text)
    return "".join(parts)
