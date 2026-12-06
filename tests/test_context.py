import pytest

from doc_context import DocContext
from doc_context.context import _EvidenceSelection
from doc_context.models import EvidenceItem
from tests.conftest import FakeLLM


def sid(ctx: DocContext, title: str) -> str:
    return next(s.id for s in ctx.sections() if s.title == title)


def test_stats_and_outline(collection):
    ctx = DocContext(collection)
    st = ctx.stats()
    assert st["documents"] == 2 and st["sections"] == 10
    assert st["edges"]["references"] >= 3
    outline = ctx.outline("cg")
    assert outline[0]["children"][1]["children"][0]["title"] == "2.1 Hospitalisation"
    text = ctx.outline_text("cg", max_depth=1)
    assert "Article 2 - Garanties" in text and "2.1 Hospitalisation" not in text


def test_references_within_and_across_documents(collection):
    ctx = DocContext(collection)
    art2 = sid(ctx, "Article 2 - Garanties")
    refs = {
        link.other.title: link
        for link in ctx.links(art2, relations=["references"])
        if link.direction == "out"
    }
    assert set(refs) == {"Article 5 - Exclusions", "Annexe B - Plafonds de remboursement"}
    resil = sid(ctx, "Résiliation")
    out = [link for link in ctx.links(resil, relations=["references"]) if link.direction == "out"]
    assert [link.other.id for link in out] == [art2]
    assert out[0].attrs["cross_document"] is True and out[0].attrs["confidence"] == 0.9
    mentions = ctx.links(resil, relations=["mentions_document"])
    assert mentions and mentions[0].other_doc_id == "cg"
    expanded = {r.title for r in ctx.expand([art2])}
    assert {"Article 5 - Exclusions", "Annexe B - Plafonds de remboursement", "Résiliation"} <= expanded


def test_search_and_locate_chunk(collection):
    ctx = DocContext(collection)
    hits = ctx.search("renouvellement des lunettes")
    assert hits[0].section.title == "2.2 Optique"
    chunk = "les lunettes (verres et monture) sont remboursées une fois tous les deux ans"
    loc = ctx.locate_chunk(chunk)
    assert loc[0].section.title == "2.2 Optique" and loc[0].method == "shingles" and loc[0].score == 1.0
    # chunk spanning two sections -> both returned
    span = (
        "sauf évolution de la vue constatée par un ophtalmologiste. Article 5 - Exclusions "
        "Ne sont pas pris en charge : les cures thermales, la chirurgie esthétique"
    )
    titles = [x.section.title for x in ctx.locate_chunk(span)]
    assert set(titles[:2]) == {"2.2 Optique", "Article 5 - Exclusions"}
    # paraphrase -> BM25 fallback
    assert ctx.locate_chunk("médiateur saisi après une réclamation")[0].method == "bm25"


def test_term_gap_and_glossary(collection):
    ctx = DocContext(collection)
    assert ctx.glossary("BRSS")["expansions"] == {"base de remboursement de la sécurité sociale": 1}
    annexe = sid(ctx, "Annexe B - Plafonds de remboursement")
    gap = ctx.term_gap("quel est le plafond pour une paire de glasses ?", [annexe])
    assert "BRSS" in gap.acronym_hints
    assert "glasses" in gap.unknown_query_terms and "plafond" not in gap.unknown_query_terms
    assert any("Optique" in t or "monture" in t for t in gap.missing_terms)
    assert any("Plafond" in t or "plafond" in t for t in gap.present_terms)
    assert ctx.acronyms_in("remboursé selon la BRSS") == {
        "BRSS": ["base de remboursement de la sécurité sociale"]
    }


def test_format_sections(collection):
    ctx = DocContext(collection)
    block = ctx.format_sections([sid(ctx, "Article 2 - Garanties")], terms=5)
    assert "Summary: Garanties hospitalisation et optique." in block
    assert "-> references" in block and "Annexe B" in block and "Key terms:" in block


def test_find_evidence_with_fake_llm(collection):
    ctx = DocContext(collection)
    art5 = sid(ctx, "Article 5 - Exclusions")
    seen = {}

    def answer(messages):
        seen["prompt"] = messages[0]["content"]
        return _EvidenceSelection(
            items=[
                EvidenceItem(section_id=art5, evidence="exclusion des cures"),
                EvidenceItem(section_id="bogus:id", evidence="hallucinated"),
            ]
        )

    ctx._llm = FakeLLM(structured={_EvidenceSelection: answer})
    ev = ctx.find_evidence("Les cures thermales sont-elles remboursées ?", "Non, elles sont exclues.")
    assert [s.id for s in ev.sections] == [art5]
    assert art5 in seen["prompt"]


def test_sync_wrapper_refuses_inside_event_loop(collection):
    import asyncio

    ctx = DocContext(collection)

    async def inner():
        with pytest.raises(RuntimeError, match="async variant"):
            ctx.find_evidence("q")

    asyncio.run(inner())
