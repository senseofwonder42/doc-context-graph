from doc_context.graph.references import find_references, title_labels
from doc_context.vocab import extract_definitions


def test_acronym_definitions():
    acr, _ = extract_definitions(
        "Le Tiers Payant (TP) s'applique. La base de remboursement de la sécurité sociale (BRSS) "
        "sert de référence. CPAM (Caisse Primaire d'Assurance Maladie) gère le dossier."
    )
    assert ("TP", "Tiers Payant") in acr
    assert ("BRSS", "base de remboursement de la sécurité sociale") in acr
    assert ("CPAM", "Caisse Primaire d'Assurance Maladie") in acr


def test_defined_terms():
    _, terms = extract_definitions("« Bénéficiaire » désigne toute personne couverte par le contrat.")
    assert terms == ["Bénéficiaire"]


def test_reference_detection_and_title_labels():
    refs = find_references(
        "conformément aux articles 5 et 7, à l'annexe B et au § 2.3 ; voir la section a"
    )
    found = {(r.kind, r.num) for r in refs}
    assert {("article", "5"), ("article", "7"), ("annexe", "b"), ("num", "2.3")} <= found
    assert not any(r.num == "a" for r in refs)
    assert ("article", "12") in title_labels("Article 12 - Résiliation")
    assert ("annexe", "b") in title_labels("Annexe B - Plafonds")
    assert ("num", "2.1") in title_labels("2.1 Hospitalisation")


def test_undefined_acronyms_vs_capitalized_words():
    from doc_context.models import Section
    from doc_context.vocab import build_vocab

    texts = [
        "DEFINITION des garanties. Le dossier SSP est transmis.",
        "DEFINITION : voir la definition ci-dessous. Le SSP valide.",
    ]
    secs = [
        Section(
            id=f"d:{i}",
            doc_id="d",
            title=f"S{i}",
            level=0,
            start_page=i + 1,
            end_page=i + 1,
            order=i,
            text=t,
            own_text=t,
        )
        for i, t in enumerate(texts)
    ]
    vocab = build_vocab(secs, {"d": texts})
    assert "SSP" in vocab["glossary"] and "DEFINITION" not in vocab["glossary"]
