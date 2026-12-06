from doc_context.collection.sections import flatten_structure
from tests.conftest import CG_PAGES, CG_STRUCTURE


def test_flatten_order_ids_and_text_slices():
    secs = flatten_structure("cg", CG_STRUCTURE, CG_PAGES)
    titles = [s.title for s in secs]
    assert titles[0].startswith("Conditions") and titles[3] == "2.1 Hospitalisation"
    assert len({s.id for s in secs}) == len(secs)
    by = {s.title: s for s in secs}
    hosp, optique, excl = by["2.1 Hospitalisation"], by["2.2 Optique"], by["Article 5 - Exclusions"]
    # page 3 holds two sections: each gets its own slice
    assert optique.text.startswith("2.2 Optique") and "cures thermales" not in optique.text
    assert excl.text.startswith("Article 5") and "cures thermales" in excl.text
    # parent full text includes children, own text stops at first child
    art2 = by["Article 2 - Garanties"]
    assert "forfait journalier" in art2.text and "forfait journalier" not in art2.own_text
    assert "annexe B" in art2.own_text
    assert hosp.parent_id == art2.id and art2.children == [hosp.id, optique.id]
    assert hosp.path == [
        "Conditions générales du contrat Santé Plus",
        "Article 2 - Garanties",
        "2.1 Hospitalisation",
    ]


def test_ids_are_stable_across_runs():
    a = [s.id for s in flatten_structure("cg", CG_STRUCTURE, CG_PAGES)]
    b = [s.id for s in flatten_structure("cg", CG_STRUCTURE, CG_PAGES)]
    assert a == b


def test_heading_on_previous_page_fixes_start_page():
    pages = ["Intro\nblabla\n2.1 Méthode\nDébut de la méthode", "suite de la méthode\n2.2 Résultats\nok"]
    structure = [
        {"title": "Intro", "start_index": 1, "end_index": 1},
        {"title": "2.1 Méthode", "start_index": 2, "end_index": 2},  # off by one
        {"title": "2.2 Résultats", "start_index": 2, "end_index": 2},
    ]
    intro, method, results = flatten_structure("d", structure, pages)
    assert method.start_page == 1 and method.text.startswith("2.1 Méthode")
    assert "suite de la méthode" in method.text and "Résultats" not in method.text
    assert intro.text == "Intro\nblabla"
    assert results.text == "2.2 Résultats\nok"
