# CLAUDE.md

Guidance for Claude Code in this repository.

## Goal

Build, once, a structured context of a **fixed** PDF collection (PageIndex trees with VLM
fallbacks, stable sections, vocabulary, section graph) and expose it as a **Python library**
(`doc_context.DocContext`) to a separate RAG diagnostic project. No server, no agent here.

## Layout

- `src/doc_context/indexing/` — vendored PageIndex (from `rag_pageindex`, MIT, see NOTICE).
  Keep changes minimal; `apage_index(..., pages=...)` accepts pre-extracted pages.
- `src/doc_context/collection/` — `builder.py` (incremental indexing, VLM page transcription),
  `sections.py` (tree -> sections, stable ids, text slicing), `store.py` (on-disk layout).
- `src/doc_context/vocab.py` — df, discriminative terms, glossary (deterministic).
- `src/doc_context/graph/` — `build.py` (structure, references, mentions, similarity),
  `references.py`, `llm_relations.py` (optional LLM typing).
- `src/doc_context/context.py` — `DocContext` query API. `build.py` — orchestration. `cli.py`.

## Commands

- `uv sync`; deps only via `uv add` / `uv remove`
- `uv run pytest` (no network: synthetic corpus + `FakeLLM` in `tests/conftest.py`)
- `uv run ruff check src tests`, `uv run ruff format`, `uv run mypy`
- `uv run doc-context --collection DIR build PDFS...` / `derive` / `info` / `search` / `gap`

## Conventions

- PDF: PyMuPDF only (`indexing/pdf/reader.py`, native text order, no `sort=True`).
- Python ≥3.11 (CNP internal packages require 3.11), line length 105, all functions annotated (ruff ANN), pathlib (PTH).
- Settings only via `doc_context.core.config.Settings` (env > .env > config.yaml > defaults).
- Never log LLM exception messages (may echo business data): use
  `doc_context.indexing.llm.errors.safe_error(exc)`. Document content only at DEBUG.
- LLM backends: `indexing/llm/openai_compatible_client.py`, `indexing/llm/cnp_gateway_client.py`
  (CNP gateway: instructor JSON mode, string system messages, transient-only retries),
  selected by `llm_provider` in `indexing/llm/factory.py`.
- Section ids must stay content-derived (never tree-position based).
- Everything after indexing must stay deterministic and cheap unless explicitly LLM-backed.
