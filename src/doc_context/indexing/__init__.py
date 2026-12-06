"""PageIndex tree construction (vendored and refactored from VectifyAI/PageIndex, see NOTICE)."""

from doc_context.indexing.llm.protocol import LLMClient
from doc_context.indexing.pipeline import apage_index, page_index
from doc_context.indexing.tree.types import IndexResult, TreeNode

__all__ = [
    "IndexResult",
    "LLMClient",
    "TreeNode",
    "apage_index",
    "page_index",
]
