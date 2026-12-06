# doc-context-graph

Contexte documentaire structuré pour **diagnostiquer et corriger une RAG métier** sur une
collection de documents fixe.

Le projet construit une fois pour toutes, pour chaque PDF de la collection :

1. un **arbre PageIndex** (table des matières raisonnée, résumés par section), avec les
   replis **VLM** quand le texte ne suffit pas (TOC illisible, pages scannées) ;
2. des **sections à identifiant stable**, avec leur texte découpé ;
3. un **vocabulaire du corpus** : termes discriminants par section, glossaire des acronymes,
   termes définis ;
4. un **graphe de sections** reliant les documents et les paragraphes entre eux (hiérarchie,
   renvois explicites, mentions d'autres documents, similarité lexicale, et en option des
   relations typées par LLM).

L'outil de diagnostic l'utilise ensuite **comme une bibliothèque Python** (`DocContext`). Ce
projet est séparé du projet de diagnostic, qui n'en dépend que de façon optionnelle.

```
PDFs ──► doc-context build ──► collection/ ──► DocContext (bibliothèque)
          PageIndex + VLM        manifest, arbres,      search, locate_chunk, related,
          sections, vocab,       pages, sections,       term_gap, find_evidence,
          graphe                 vocab, graphe          ask_pages, format_sections…
```

## Installation

```bash
uv sync
cp .env.example .env      # LLM_API_KEY, ou les variables CNP (voir plus bas)
```

Dans le projet de diagnostic, ajouter la dépendance :

```bash
uv add "doc-context-graph @ git+https://github.com/senseofwonder42/doc-context-graph"
```

### Passerelle LLM CNP Assurances

Le client `CnpGatewayClient` (`llm_provider: cnp`) passe par la passerelle Kong du Lab data
science. Il s'appuie sur les librairies internes `cnp-oauth-utils` et `cnp-worker`.

```bash
# dans le projet qui utilise la bibliothèque (Python 3.11, registre Nexus CNP configuré)
uv add cnp-oauth-utils==1.2.8 cnp-worker==5.9.3
uv add "doc-context-graph[cnp] @ git+https://github.com/senseofwonder42/doc-context-graph"
```

Dans `.env` (voir `.env.example`) : `LLM_PROVIDER=cnp`, `CNP_CLIENT_ID`, `CNP_CLIENT_SECRET`,
les variables `LAB_CONFIG__*` et le bundle de certificats. Dans `config.yaml` : `llm_model` et
`llm_vision_model`, par exemple `dl-gpt-6-astra-2026-09-03` pour les deux, puisque ce modèle
est aussi un VLM.

Ce que le client prend en charge :

- **Ordre de chargement** : le `.env` est chargé avant de créer `LlmHandler`, qui lit ses
  variables `LAB_CONFIG__*` au moment où il est créé.
- **Sorties structurées** : elles passent par `instructor` en `Mode.JSON`, le mode tools étant
  refusé par la passerelle.
- **Messages system** : ils sont toujours convertis en chaîne, y compris ceux qu'`instructor`
  génère pour une requête qui contient une image.
- **Choix du modèle** : les appels qui contiennent une image partent sur `llm_vision_model`.
- **Concurrence et reprises** : `cnp_concurrency` appels au plus en parallèle (3 par défaut).
  Seules les erreurs transitoires (429, 502, 503, 504, timeouts) sont reprises, avec un backoff
  exponentiel.
- **Paramètres envoyés** : ni `temperature` ni limite de tokens, comme dans la configuration
  validée chez vous. On peut les activer avec `cnp_send_temperature` et `cnp_max_tokens_param`.
- **Journaux** : on n'y écrit **jamais le texte d'une exception LLM**, qui peut contenir des
  données métier, mais seulement son type et son statut HTTP. Cette règle vaut pour toute la
  bibliothèque, pipeline PageIndex compris. Les extraits de table des matières ne sont plus
  écrits qu'au niveau DEBUG.

Si l'on passe déjà un client configuré à `DocContext(..., llm=...)` ou à `build(...)`, aucun
réglage n'est nécessaire. On peut aussi construire le client soi-même :

```python
from doc_context.indexing.llm.cnp_gateway_client import CnpGatewayClient
client = CnpGatewayClient(model="dl-gpt-6-astra-2026-09-03",
                          client_factory=lambda use_async: get_client(use_async))  # ton get_client existant
```

## Construire la collection

```bash
uv run doc-context --collection collection build chemin/vers/pdfs/
uv run doc-context --collection collection info
```

- **Incrémental** : un document dont le contenu (sha256) n'a pas changé n'est pas réindexé.
  `--force` force la réindexation, et `--prune` retire de la collection les documents absents
  des entrées.
- `--llm-relations` fait typer par le LLM les liens candidats (voir plus bas).
- `derive` recalcule les sections, le vocabulaire et le graphe **sans réindexer**. C'est gratuit
  quand ces étapes n'utilisent pas le LLM.

Tous les réglages sont dans `config.yaml`, surchargeables par variables d'environnement.

### Utilisation du VLM

| Réglage | Effet |
|---|---|
| `pageindex_vision_mode: fallback` | Logique reprise de `rag_pageindex` : quand un titre de la table des matières ne peut pas être localisé dans le texte, ou que l'extraction sans table des matières échoue à la vérification, les pages sont rendues en image et envoyées au VLM. |
| `vlm_transcribe_pages: empty` | Les pages sans texte extractible (scans, pages-images, moins de `vlm_transcribe_min_chars` caractères) sont **transcrites par le VLM avant PageIndex**. L'arbre, la recherche et le graphe fonctionnent donc aussi sur les scans. |
| `vlm_transcribe_pages: all` | **Toutes les pages** sont transcrites par le VLM : tableaux en markdown, schémas décrits, mises en page mixtes. Cela fait un appel VLM par page, à budgéter sur une grosse collection ; c'est fait une fois, car un document inchangé n'est pas réindexé. Une page dont la transcription échoue garde son texte extrait. |
| `pageindex_vision_max_images_per_call: 4` | Nombre de pages consécutives envoyées dans chaque appel VLM de structure : reconstruction de l'arbre, localisation des titres. Il y a moins d'appels, et le modèle voit les titres qui se poursuivent d'une page à l'autre. |
| `pageindex_vision_concurrency: 4` | Nombre d'appels VLM de reconstruction lancés en parallèle par document. Les résultats sont remis dans l'ordre des pages, et un paquet en échec est ignoré sans bloquer les autres. |
| `copy_source_pdfs: true` | Le PDF est copié dans la collection, ce qui permet `DocContext.ask_pages()` (questions posées au VLM sur les images des pages : tableaux, schémas). |

Les pages transcrites sont listées dans `DocumentInfo.transcribed_pages`. Pour ces pages,
`pages.json` conserve aussi le texte extrait du PDF (`pdf_text`), et chaque section en garde
une copie (`raw_own_text`). La raison : les chunks de la RAG métier viennent de l'extraction
PDF, pas de la transcription. `locate_chunk` cherche donc dans les deux versions, et retrouve
l'origine d'un chunk même quand la page a été transcrite par le VLM.

Pour passer une collection existante en mode `all`, il faut la réindexer avec `--force`.

**Parallélisme.** Les appels LLM et VLM sont asynchrones à tous les niveaux : plusieurs
documents à la fois (`index_concurrency`), pages transcrites en parallèle
(`vlm_transcribe_concurrency`), paquets de reconstruction de structure en parallèle
(`pageindex_vision_concurrency`), titres à relocaliser et résumés de sections en parallèle.
Le plafond effectif reste celui du client LLM : avec la passerelle CNP, `cnp_concurrency`
limite le nombre total de requêtes simultanées dans le processus. C'est le réglage à augmenter
en premier si la passerelle le tolère.

## Contenu de la collection

```
collection/
  manifest.json                      documents (id, titre, hash, pages, description…)
  documents/<doc_id>/structure.json  résultat PageIndex brut
  documents/<doc_id>/pages.json      texte de chaque page (source : pdf | vlm)
  documents/<doc_id>/source.pdf      copie du PDF
  sections.jsonl                     sections aplaties : id stable, chemin, pages, résumé, texte
  vocab.json                         fréquences, termes par section, glossaire, termes définis
  graph.json                         graphe (nœuds + arêtes typées)
```

**Identifiants stables.** `doc_id` = nom de fichier simplifié + début du hash du contenu.
`section_id` = `doc_id:` + hash(titre, pages, profondeur). Ils ne dépendent pas de la position
dans l'arbre : les annotations et règles de l'outil de diagnostic qui les référencent restent
valides tant que le document ne change pas.

**Texte des sections.** Le texte d'une section commence là où son titre est retrouvé, la
recherche se faisant de préférence sur un titre en début de ligne et sur un texte normalisé
(ligatures, accents, casse). Il s'arrête au début de la section suivante. `own_text` exclut les
sous-sections. Les numéros de page de PageIndex sont corrigés quand le titre est trouvé sur la
page précédente.

## Le graphe : ce qu'il contient et ce qu'il vaut

| Relation | Origine | Fiabilité | Usage pour le diagnostic |
|---|---|---|---|
| `contains`, `next` | arbre PageIndex | haute | remonter au contexte parent, aux sections voisines |
| `references` | regex « article 12 », « annexe B », « § 2.3 », « section 4.1 » résolues sur les titres ; entre documents si l'autre document est nommé à proximité | haute (confiance 1.0 / 0.9 ; 0.6 ou 0.3 si ambigu) | questions qui nécessitent plusieurs sections : règle + exception, plafond en annexe |
| `mentions_document` | le titre ou le nom d'un autre document apparaît dans le texte | moyenne | dépendances entre documents |
| `similar` | similarité tf-idf des textes propres (top-k, hors lignée parent/enfant) | moyenne | doublons, sections concurrentes au retrieval, vocabulaire partagé |
| `depends_on`, `complements`, `contradicts`, `supersedes`, `duplicates` | **optionnel** : le LLM type les paires candidates (renvois puis similarités) | dépend du modèle, avec justification | conflits de sources, conditions cachées |

Sans LLM, le graphe est entièrement déterministe et ne coûte rien. Il est utile dès que les
documents se renvoient les uns aux autres. Les relations LLM valent le coût surtout pour
détecter les **contradictions** et les **remplacements de version**.

## Utilisation depuis l'outil de diagnostic

```python
from doc_context import DocContext

ctx = DocContext("collection")            # LLM/VLM créé à la demande depuis les settings
# ou DocContext("collection", llm=mon_client)  (protocole doc_context.indexing.LLMClient)
```

### Les trois étapes de la RAG métier

**1. Où est la bonne réponse ?** C'est la vérité terrain pour une question d'évaluation.

```python
ev = ctx.find_evidence(question, expected_answer)   # LLM sur candidats BM25 + voisins du graphe
gold = [s.id for s in ev.sections]
```

**2. Où l'information s'est-elle perdue ?**

```python
retrieved = {loc[0].section.id for loc in ctx.locate_chunks(retrieved_chunks) if loc}
kept      = {loc[0].section.id for loc in ctx.locate_chunks(filtered_chunks) if loc}
# gold ⊄ retrieved             -> prompt de RÉÉCRITURE
# gold ⊂ retrieved, ⊄ kept     -> prompt de FILTRE
# gold ⊂ kept                  -> prompt de GÉNÉRATION
```

**3. Quel contexte injecter dans la correction ?**

```python
# Réécriture : vocabulaire manquant, acronymes, mots absents du corpus
gap = ctx.term_gap(rewritten_query, gold)
gap.missing_terms        # termes exacts du corpus, les plus discriminants d'abord
gap.acronym_hints        # {"BRSS": ["base de remboursement de la sécurité sociale"]}
gap.unknown_query_terms  # mots de la requête qui n'existent pas dans le corpus

# Filtre / génération : sections liées dont la réponse dépend
ctx.related(gold[0])                 # renvois, relations typées, similarités
ctx.expand(gold, hops=1)             # voisinage à vérifier ou à conserver

# Bloc markdown prêt à insérer dans le prompt du diagnostiqueur
print(ctx.format_sections(gold, text="own", terms=10))
```

### Référence de l'API

| Méthode | Rôle |
|---|---|
| `documents()`, `document(id)` | documents de la collection |
| `outline(doc_id)`, `outline_text(doc_id, max_depth, summaries)` | table des matières (dictionnaire imbriqué ou texte compact) |
| `section(id)`, `ref(id)`, `section_text(id, own=)`, `ancestors(id)`, `children(id)` | navigation |
| `page_text(doc_id, "3-5")` | texte brut des pages |
| `search(query, k, doc_ids, leaves_only)` | BM25 sur titre ×3 + résumé + texte propre |
| `locate_chunk(text)`, `locate_chunks(texts)` | section(s) d'origine d'un chunk retrouvé (shingles, repli BM25) |
| `links(id, relations, include_structure)`, `related(id)`, `expand(ids, hops)`, `path(a, b)` | graphe |
| `terms(id)`, `glossary(acr)`, `acronyms_in(text)`, `defined_terms()` | vocabulaire |
| `term_gap(query, section_ids)`, `unknown_terms(query)` | écart de vocabulaire, pour la réécriture |
| `find_evidence(q, answer)` / `afind_evidence` | localisation par LLM des sections qui contiennent la preuve |
| `ask_pages(doc_id, pages, q)`, `ask_section(id, q)` / `a*` | question au VLM sur les images des pages |
| `format_sections(ids, text, links, terms)` | bloc markdown pour prompt |
| `stats()` | compteurs |

Les méthodes `a*` sont asynchrones. Leurs variantes synchrones refusent de tourner dans une
boucle d'événements déjà active.

Pour exposer ces méthodes comme outils d'un agent, il suffit de les envelopper. Leurs
signatures sont typées et les retours sont des modèles pydantic, faciles à sérialiser avec
`.model_dump()`.

## Développement

```bash
uv run pytest            # corpus synthétique + LLM factice : aucun appel réseau
uv run ruff check src tests && uv run ruff format
uv run mypy
```

**Limites connues.**
- Les références sont détectées par motifs français et anglais (article, annexe, chapitre,
  section, §…). Une numérotation métier exotique demandera d'ajouter des motifs dans
  `graph/references.py`.
- Les tests couvrent le découpage, le vocabulaire, le graphe, l'API, le transcripteur VLM et la
  construction incrémentale, avec un PageIndex factice. Le pipeline PageIndex lui-même est
  repris tel quel de `rag_pageindex`.

## Crédits

`src/doc_context/indexing/` reprend la version restructurée de
[VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex) (licence MIT) issue de
`rag_pageindex`. Voir `src/doc_context/indexing/NOTICE`.
