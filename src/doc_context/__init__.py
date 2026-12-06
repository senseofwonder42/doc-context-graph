"""doc_context: PageIndex trees + section graph of a fixed document collection,
queried as a Python library by a RAG diagnostic tool."""

from doc_context.context import DocContext
from doc_context.models import (
    ChunkLocation,
    DocumentInfo,
    Evidence,
    Link,
    SearchHit,
    Section,
    SectionRef,
    TermGap,
)

__all__ = [
    "ChunkLocation",
    "DocContext",
    "DocumentInfo",
    "Evidence",
    "Link",
    "SearchHit",
    "Section",
    "SectionRef",
    "TermGap",
]
