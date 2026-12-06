from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from doc_context.build import derive
from doc_context.collection.store import CollectionStore
from doc_context.core.config import Settings
from doc_context.indexing.llm.protocol import LLMResponse
from doc_context.models import DocumentInfo

CG_PAGES = [
    "Conditions générales du contrat Santé Plus\n"
    "Article 1 - Objet du contrat\n"
    "Le présent contrat a pour objet le remboursement des frais de santé de l'adhérent. "
    "Le Tiers Payant (TP) dispense l'adhérent de l'avance des frais "
    "chez les professionnels conventionnés.",
    "Article 2 - Garanties\n"
    "Le contrat couvre les frais d'hospitalisation et d'optique, sous réserve des exclusions prévues "
    "à l'article 5 et dans la limite des plafonds de l'annexe B.\n"
    "2.1 Hospitalisation\n"
    "Les frais de séjour, les honoraires du chirurgien et le forfait journalier hospitalier "
    "sont pris en "
    "charge dès le premier jour d'hospitalisation, sans délai de carence.",
    "2.2 Optique\n"
    "Les lunettes (verres et monture) sont remboursées une fois tous les deux ans par bénéficiaire, "
    "sauf évolution de la vue constatée par un ophtalmologiste.\n"
    "Article 5 - Exclusions\n"
    "Ne sont pas pris en charge : les cures thermales, la chirurgie esthétique, les lentilles jetables "
    "et les frais engagés avant la date d'effet du contrat.",
    "Annexe B - Plafonds de remboursement\n"
    "Hospitalisation : 300 % de la base de remboursement de la sécurité sociale (BRSS). "
    "Optique : 200 euros par équipement, monture limitée à 100 euros. "
    "Le forfait journalier hospitalier est remboursé intégralement.",
]
CG_STRUCTURE = [
    {
        "title": "Conditions générales du contrat Santé Plus",
        "node_id": "0000",
        "start_index": "1",
        "end_index": "4",
        "summary": "Conditions générales du contrat santé.",
        "nodes": [
            {
                "title": "Article 1 - Objet du contrat",
                "node_id": "0001",
                "start_index": "1",
                "end_index": "1",
                "summary": "Objet du contrat et tiers payant.",
            },
            {
                "title": "Article 2 - Garanties",
                "node_id": "0002",
                "start_index": "2",
                "end_index": "3",
                "summary": "Garanties hospitalisation et optique.",
                "nodes": [
                    {
                        "title": "2.1 Hospitalisation",
                        "node_id": "0003",
                        "start_index": "2",
                        "end_index": "2",
                        "summary": "Prise en charge de l'hospitalisation.",
                    },
                    {
                        "title": "2.2 Optique",
                        "node_id": "0004",
                        "start_index": "3",
                        "end_index": "3",
                        "summary": "Renouvellement des lunettes.",
                    },
                ],
            },
            {
                "title": "Article 5 - Exclusions",
                "node_id": "0005",
                "start_index": "3",
                "end_index": "3",
                "summary": "Liste des exclusions.",
            },
            {
                "title": "Annexe B - Plafonds de remboursement",
                "node_id": "0006",
                "start_index": "4",
                "end_index": "4",
                "summary": "Plafonds en pourcentage de la BRSS.",
            },
        ],
    }
]
NOTICE_PAGES = [
    "Notice d'information Santé Plus\n"
    "Résiliation\n"
    "L'adhérent peut résilier son adhésion chaque année avec un préavis de deux mois. "
    "Les garanties décrites à l'article 2 des Conditions générales du contrat Santé Plus cessent "
    "à la date de résiliation.",
    "Réclamations\n"
    "En cas de désaccord, l'adhérent peut saisir le médiateur de l'assurance après avoir adressé "
    "une réclamation écrite au service clients.",
]
NOTICE_STRUCTURE = [
    {
        "title": "Notice d'information Santé Plus",
        "node_id": "0000",
        "start_index": "1",
        "end_index": "2",
        "nodes": [
            {
                "title": "Résiliation",
                "node_id": "0001",
                "start_index": "1",
                "end_index": "1",
                "summary": "Modalités de résiliation.",
            },
            {
                "title": "Réclamations",
                "node_id": "0002",
                "start_index": "2",
                "end_index": "2",
                "summary": "Réclamations et médiation.",
            },
        ],
    },
]


def write_doc(
    store: CollectionStore,
    doc_id: str,
    file_name: str,
    title: str,
    pages: list[str],
    structure: list[dict[str, Any]],
) -> None:
    store.save_structure(doc_id, {"doc_name": file_name, "structure": structure})
    store.save_pages(doc_id, [{"page": i + 1, "text": t, "source": "pdf"} for i, t in enumerate(pages)])
    store.upsert_document(
        DocumentInfo(
            doc_id=doc_id,
            file_name=file_name,
            title=title,
            sha256="0" * 64,
            page_count=len(pages),
            indexed_at="2026-01-01T00:00:00+00:00",
            model="fake",
        )
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, graph_similarity_min_score=0.05)  # type: ignore[call-arg]


@pytest.fixture
def collection(tmp_path: Path, settings: Settings) -> Path:
    store = CollectionStore(tmp_path / "col")
    write_doc(
        store,
        "cg",
        "conditions_generales.pdf",
        "Conditions générales du contrat Santé Plus",
        CG_PAGES,
        CG_STRUCTURE,
    )
    write_doc(
        store, "notice", "notice.pdf", "Notice d'information Santé Plus", NOTICE_PAGES, NOTICE_STRUCTURE
    )
    asyncio.run(derive(store, settings=settings))
    return store.root


class FakeLLM:
    """Minimal LLMClient: scripted structured answers, echo for text calls."""

    def __init__(
        self, structured: dict[type, Any] | None = None, text: str = "transcribed text"
    ) -> None:
        self.structured = structured or {}
        self.text = text
        self.calls: list[Any] = []

    @property
    def model(self) -> str:
        return "fake-model"

    def complete(self, messages: Any, **kw: Any) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(content=self.text, finish_reason="finished")

    async def acomplete(self, messages: Any, **kw: Any) -> LLMResponse:
        return self.complete(messages)

    def complete_structured(self, messages: Any, response_model: type[BaseModel], **kw: Any) -> Any:
        self.calls.append(messages)
        value = self.structured[response_model]
        return value(messages) if callable(value) else value

    async def acomplete_structured(
        self, messages: Any, response_model: type[BaseModel], **kw: Any
    ) -> Any:
        return self.complete_structured(messages, response_model)

    def count_tokens(self, text: str) -> int:
        return len(text) // 4
