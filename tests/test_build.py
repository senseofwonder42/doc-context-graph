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


class FlakyVLM(FakeLLM):
    """Transcribes each page as 'VLM <n>' (n = call order) and fails on the 2nd call."""

    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    async def acomplete(self, messages, **kw):
        self.n += 1
        if self.n == 2:
            raise TimeoutError("timed out with données métier")
        self.text = f"# Titre\n| Garantie | Plafond |\n| Optique | 200 € |\nVLM {self.n}"
        return self.complete(messages)


def test_build_all_pages_mode(tmp_path, monkeypatch):
    raw = "Le forfait journalier hospitalier est rembourse integralement sans delai de carence."
    pdf = make_pdf(tmp_path / "tableaux.pdf", [raw, "Optique : 200 euros par equipement.", raw])
    received = []

    async def fake_page_index(source, *, llm, settings, pages):
        received.append([p.text for p in pages])
        return {
            "doc_name": "tableaux.pdf",
            "structure": [{"title": "Tableaux", "node_id": "0000", "start_index": 1, "end_index": 3}],
        }

    monkeypatch.setattr(builder_mod, "apage_index", fake_page_index)
    settings = Settings(_env_file=None, vlm_transcribe_pages="all", vlm_transcribe_concurrency=1)  # type: ignore[call-arg]
    col = tmp_path / "col"
    report, _ = asyncio.run(build([pdf], col, llm=FlakyVLM(), settings=settings))
    assert len(report.indexed) == 1

    ctx = DocContext(col)
    doc = ctx.documents()[0]
    # every page sent to the VLM; page 2 failed and kept its extracted text
    assert doc.transcribed_pages == [1, 3]
    texts = received[0]
    assert texts[0].endswith("VLM 1") and texts[2].endswith("VLM 3")
    assert texts[1].startswith("Optique : 200 euros")
    pages = ctx.store.load_pages(doc.doc_id)
    assert pages[0]["source"] == "vlm" and pages[0]["pdf_text"].startswith("Le forfait")
    assert pages[1]["source"] == "pdf" and "pdf_text" not in pages[1]

    # a chunk cut from the PDF text (as the RAG does) is still located exactly
    sec = ctx.sections()[0]
    assert "VLM 1" in sec.own_text and "Le forfait" in sec.raw_own_text
    loc = ctx.locate_chunk("le forfait journalier hospitalier est rembourse integralement")
    assert loc[0].section.id == sec.id and loc[0].method == "shingles" and loc[0].score == 1.0
