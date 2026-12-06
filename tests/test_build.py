import asyncio
from pathlib import Path

import pymupdf

from doc_context import DocContext
from doc_context.build import build
from doc_context.collection import builder as builder_mod
from doc_context.core.config import Settings
from tests.conftest import FakeLLM


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    return path


def test_build_incremental_with_vlm_transcription(tmp_path, monkeypatch):
    pdf = make_pdf(
        tmp_path / "Contrat Démo.pdf",
        ["Article 1 - Objet\nLe contrat couvre les frais de sante de l'adherent.", ""],
    )
    calls = []

    async def fake_page_index(source, *, llm, settings, pages):
        calls.append([p.text for p in pages])
        return {
            "doc_name": Path(source).name,
            "doc_description": "Contrat de démonstration",
            "structure": [
                {
                    "title": "Article 1 - Objet",
                    "node_id": "0000",
                    "start_index": 1,
                    "end_index": 2,
                    "summary": "Objet.",
                }
            ],
        }

    monkeypatch.setattr(builder_mod, "apage_index", fake_page_index)
    settings = Settings(_env_file=None, vlm_transcribe_pages="empty")  # type: ignore[call-arg]
    llm = FakeLLM(text="Annexe scannée : tableau des garanties")
    col = tmp_path / "col"

    report, stats = asyncio.run(build([pdf], col, llm=llm, settings=settings))
    assert len(report.indexed) == 1 and stats["sections"] == 1
    # page 2 was empty -> transcribed by the VLM and passed to PageIndex
    assert calls[0][1] == "Annexe scannée : tableau des garanties"
    ctx = DocContext(col)
    doc = ctx.documents()[0]
    assert doc.doc_id.startswith("contrat-demo-") and doc.transcribed_pages == [2]
    assert (col / doc.source_pdf).exists()
    assert "tableau des garanties" in ctx.page_text(doc.doc_id, "2")[2]

    # second run: unchanged document is skipped
    report2, _ = asyncio.run(build([pdf], col, llm=llm, settings=settings))
    assert report2.skipped == [doc.doc_id] and len(calls) == 1

    # ask_pages renders the stored PDF and calls the VLM with images
    llm.text = "réponse VLM"
    ctx._llm = llm
    assert ctx.ask_pages(doc.doc_id, "1-2", "Que couvre le contrat ?") == "réponse VLM"
    content = llm.calls[-1][0]["content"]
    assert sum(1 for part in content if part["type"] == "image_url") == 2
