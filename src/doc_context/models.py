"""Data models shared by the builder and the DocContext API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    """One indexed document of the collection."""

    doc_id: str
    file_name: str
    title: str
    sha256: str
    page_count: int
    description: str | None = None
    source_pdf: str | None = None  # path relative to the collection dir
    indexed_at: str
    model: str
    transcribed_pages: list[int] = Field(default_factory=list)


class Section(BaseModel):
    """A node of a document's PageIndex tree, flattened, with a stable id."""

    id: str
    doc_id: str
    node_id: str | None = None  # PageIndex node_id (not stable across re-indexing)
    title: str
    level: int
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    path: list[str] = Field(default_factory=list)  # titles from root to this section
    start_page: int
    end_page: int
    order: int  # pre-order position within the document
    summary: str | None = None
    text: str = ""  # best-effort text of the section, subsections included
    own_text: str = ""  # text before the first subsection
    # PDF-extracted own text, only when pages were VLM-transcribed (used to locate chunks)
    raw_own_text: str = ""


class SectionRef(BaseModel):
    """Compact view of a section, cheap to put in a prompt."""

    id: str
    doc_id: str
    title: str
    path: str
    pages: str
    summary: str | None = None


class SearchHit(BaseModel):
    section: SectionRef
    score: float
    snippet: str


class Link(BaseModel):
    """An edge of the section graph seen from one section."""

    relation: str
    direction: str  # "out" (this -> other) or "in" (other -> this)
    other: SectionRef | None = None
    other_doc_id: str | None = None  # for document-level mentions
    attrs: dict[str, Any] = Field(default_factory=dict)


class ChunkLocation(BaseModel):
    section: SectionRef
    score: float
    method: str  # "shingles" (exact overlap) or "bm25" (fallback)


class TermGap(BaseModel):
    """Discriminative vocabulary of target sections absent from a query."""

    missing_terms: list[str]
    present_terms: list[str]
    acronym_hints: dict[str, list[str]]  # acronym -> expansions, when one form is missing
    unknown_query_terms: list[str]  # query words that never appear in the corpus


class EvidenceItem(BaseModel):
    section_id: str
    evidence: str


class Evidence(BaseModel):
    question: str
    sections: list[SectionRef]
    items: list[EvidenceItem]
