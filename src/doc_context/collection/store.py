"""On-disk layout of a collection.

```
<collection>/
  manifest.json                    documents + build metadata
  documents/<doc_id>/structure.json  raw PageIndex result
  documents/<doc_id>/pages.json      [{"page": 1, "text": "...", "source": "pdf"|"vlm"}]
  documents/<doc_id>/source.pdf      copy of the PDF (for page rendering)
  sections.jsonl                   flattened sections with stable ids and text
  vocab.json                       document frequencies, section terms, glossary
  graph.json                       section graph (nodes + typed edges)
```
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from doc_context.models import DocumentInfo, Section

MANIFEST = "manifest.json"
SECTIONS = "sections.jsonl"
VOCAB = "vocab.json"
GRAPH = "graph.json"
FORMAT_VERSION = 1


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:  # noqa: ANN401
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:  # noqa: ANN401
    return json.loads(path.read_text(encoding="utf-8"))


class CollectionStore:
    """Read/write helper around a collection directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # --- manifest -------------------------------------------------------
    def load_manifest(self) -> dict[str, Any]:
        path = self.root / MANIFEST
        if not path.exists():
            return {"format_version": FORMAT_VERSION, "documents": {}}
        return _read_json(path)

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["format_version"] = FORMAT_VERSION
        manifest["updated_at"] = now_iso()
        _write_json(self.root / MANIFEST, manifest)

    def documents(self) -> list[DocumentInfo]:
        docs = self.load_manifest()["documents"]
        return [DocumentInfo.model_validate(d) for d in docs.values()]

    def upsert_document(self, info: DocumentInfo) -> None:
        manifest = self.load_manifest()
        manifest["documents"][info.doc_id] = info.model_dump()
        self.save_manifest(manifest)

    def remove_document(self, doc_id: str) -> None:
        manifest = self.load_manifest()
        manifest["documents"].pop(doc_id, None)
        self.save_manifest(manifest)

    # --- per-document files -------------------------------------------
    def doc_dir(self, doc_id: str) -> Path:
        return self.root / "documents" / doc_id

    def save_structure(self, doc_id: str, result: dict[str, Any]) -> None:
        _write_json(self.doc_dir(doc_id) / "structure.json", result)

    def load_structure(self, doc_id: str) -> dict[str, Any]:
        return _read_json(self.doc_dir(doc_id) / "structure.json")

    def save_pages(self, doc_id: str, pages: list[dict[str, Any]]) -> None:
        _write_json(self.doc_dir(doc_id) / "pages.json", pages)

    def load_pages(self, doc_id: str) -> list[dict[str, Any]]:
        return _read_json(self.doc_dir(doc_id) / "pages.json")

    def has_document(self, doc_id: str) -> bool:
        d = self.doc_dir(doc_id)
        return (d / "structure.json").exists() and (d / "pages.json").exists()

    # --- derived artifacts --------------------------------------------
    def save_sections(self, sections: list[Section]) -> None:
        path = self.root / SECTIONS
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for s in sections:
                f.write(s.model_dump_json() + "\n")

    def load_sections(self) -> list[Section]:
        path = self.root / SECTIONS
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as f:
            return [Section.model_validate_json(line) for line in f if line.strip()]

    def save_vocab(self, vocab: dict[str, Any]) -> None:
        _write_json(self.root / VOCAB, vocab)

    def load_vocab(self) -> dict[str, Any] | None:
        path = self.root / VOCAB
        return _read_json(path) if path.exists() else None

    def save_graph(self, graph: dict[str, Any]) -> None:
        _write_json(self.root / GRAPH, graph)

    def load_graph(self) -> dict[str, Any] | None:
        path = self.root / GRAPH
        return _read_json(path) if path.exists() else None
