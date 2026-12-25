# Rapport de tests — DawaLink (Séance 6, partie A)

## Commandes CI

À lancer à la racine du dépôt, avec Python 3.11 ou 3.12 :

```bash
pip install -r requirements.txt -r backend/requirements.txt
ruff check . && ruff format --check . && mypy && pytest -q --cov --cov-report=term-missing
```

- `mypy` sans argument lit `[tool.mypy]` dans `pyproject.toml` : mode strict sur `backend/app`, non strict sur `scripts/`.
- `pytest -q` exclut les tests `slow` (`addopts = "-m 'not slow' -p no:langsmith_plugin"`). La suite ne demande ni réseau, ni Docker, ni clé API, ni modèle.
- `--cov` mesure `backend/app` et `scripts`. La commande échoue sous 80 % (`fail_under = 80`).
- Aucun secret n'est nécessaire. Les tests construisent leurs `Settings` avec `_env_file=None` et une fausse clé.

Tests lents, en local ou dans un job séparé : `pytest -m slow` (voir plus bas).

## 1. Résultats

| | Avant (début de séance) | Après |
|---|---|---|
| Tests exécutés par `pytest -q` | 178 | 247 (+ 9 `slow` exclus) |
| Durée annoncée par pytest | 14,71 s | **1,8 à 2,0 s** |
| Durée réelle de la commande (mesurée) | ≈ 17 s | ≈ 4,5 s |
| Couverture `backend/app` + `scripts` | 80 % | **99,95 %** |
| `ruff check .` | OK | OK |
| `ruff format --check .` | 1 fichier à reformater | OK |
| `mypy` | aucune configuration dans `pyproject.toml` (21 erreurs en strict sur le backend, 20 sur les scripts) | `Success: no issues found in 34 source files` |
| `# type: ignore` dans `backend/app` et `scripts` | 6 | 0 |

**Lire les deux durées.** pytest lance son chronomètre après avoir chargé `backend/tests/conftest.py`, et ce chargement importe déjà l'application. Le temps réel de la commande (≈ 4,5 s) contient en plus :

- le démarrage de Python ;
- l'import des bibliothèques. Mesuré seul, `python -c "import qdrant_client, fastapi, sqlalchemy, sse_starlette, langchain_text_splitters, pymupdf, rank_bm25, pytest"` prend 2,3 s, dont environ 1 s pour qdrant_client et ses modèles pydantic générés.

Ce coût ne dépend pas des tests, et on ne peut le réduire qu'en ne testant plus ces modules.

Ce qui a fait passer de 15 s à 2 s :

- les tests qui chargeaient un vrai tokenizer, lisaient les vrais PDF ou lançaient `page.find_tables()` de PyMuPDF (≈ 1,5 s au premier appel) sont passés en `slow` ;
- leur logique est maintenant couverte par des tests rapides sur des pages et tableaux simulés ;
- l'import de `transformers` en tête de `tests/test_ingest.py` (≈ 1,1 s) a été retiré ;
- le plugin pytest de langsmith (≈ 0,5 s) est désactivé.

## 2. Stratégie : la pyramide

```
             ┌───────────────────────────┐
             │ Évaluation Ragas (hors CI)│  scripts/evaluate_rag.py sur le Golden Dataset :
             │ vrais modèles + Mistral   │  vraie API, payante et lente, lancée à la main
             ├───────────────────────────┤
             │ Lents (pytest -m slow)    │  9 tests : vrais PDF, tokenizer bge-m3,
             │                           │  détection de tableaux PyMuPDF (≈ 85 s)
             ├───────────────────────────┤
             │ Intégration (≈ 70 tests)  │  API FastAPI via httpx + ASGITransport, SSE,
             │                           │  lifespan, Qdrant en mémoire, CLI des scripts
             ├───────────────────────────┤
             │ Unitaires (≈ 175 tests)   │  DTO, RRF, BM25, prompt, refus hors contexte,
             │                           │  reranker, découpage, métriques, Golden Dataset
             └───────────────────────────┘
```

**Unitaires**

| Module de test | Cible |
|---|---|
| `backend/tests/test_schemas.py` | Validation des DTO : prompt vide, trop long ou fait d'espaces, médicament inconnu, taille de page. |
| `test_retrieval.py` | Tokenisation BM25 (accents, ponctuation), RRF (ordre, égalités, doublons), filtres Qdrant, timings. |
| `test_rag_engine.py` | Construction du prompt, numérotation des citations, refus sans contexte, latences. |
| `test_reranker.py`, `test_llm.py` | Tri par score, fermeture du flux Mistral, détection du SDK v1 ou v2. |
| `tests/test_chunking.py`, `test_check_golden.py`, `test_evaluate_rag.py`, `test_benchmark_chunking.py` | Découpage par rubrique, contrôle du Golden Dataset, métriques de recherche (recall@k, MRR), relances sur quota. |

**Intégration**

`backend/tests/test_api.py` interroge l'application réelle (`create_app`) avec des services simulés :

- `/health`, à l'état OK et à l'état dégradé ;
- `/api/v1/chat` ;
- `/api/v1/chat/stream`, en `text/event-stream`, paquets `data:` dans l'ordre `status → sources → status → token… → done`, et un événement `error` quand le LLM échoue ;
- conversations ;
- disponibilité en pharmacie (médicament inconnu : 422) ;
- erreurs : 422, 500, 503.

`test_container.py` exécute le vrai lifespan. Les tests des scripts appellent leurs `main()` avec un Qdrant en mémoire (`QdrantClient(":memory:")`) ou un faux moteur RAG (`tests/rag_fakes.py`).

**Évaluation Ragas, hors CI**

Elle juge la qualité des réponses (fidélité, pertinence, précision et rappel du contexte) avec un LLM juge. Elle dépend du réseau, du quota Mistral et du modèle, et ses scores varient d'un passage à l'autre. Ce n'est donc pas un test de non-régression. En CI, on teste seulement le **code** de l'évaluation : orchestration, agrégation, gestion d'erreur d'une métrique, rapport JSON. Ragas et le client OpenAI y sont remplacés par de faux modules.

## 3. Ce qui est simulé, et pourquoi

| Dépendance réelle | Doublure | Où | Pourquoi |
|---|---|---|---|
| Client Qdrant (`QdrantClient`, **synchrone**, appelé via `asyncio.to_thread`) | `qdrant_mock()` : `MagicMock(spec=QdrantClient)`. Pour les scripts : `QdrantClient(":memory:")`. | `backend/tests/api_fakes.py`, fixture `qdrant` | Pas de serveur ni de Docker. Le `spec` refuse un attribut qui n'existe pas dans le vrai client. Le mode mémoire teste les vraies requêtes de filtre et de scroll. |
| API Mistral (**async** : `chat.stream_async`, `chat.complete_async`) | `mistral_client_mock()` (`AsyncMock`) et `FakeMistralStream` (itérable async avec `close()`) | `backend/tests/fakes.py`, fixture `mistral_client` | Pas de clé, pas de coût, pas de quota. On peut provoquer un flux coupé, une erreur 401 ou 402, ou un client fermé en cours de route. |
| LLM du moteur | `FakeLLM` / `StreamingLLM` (jetons fixes, erreur au choix) | `fakes.py`, `tests/rag_fakes.py` | Réponses déterministes, pour vérifier l'ordre des événements SSE et les citations. |
| Cross-encoder (bge-reranker) | `KeywordCrossEncoder`, enveloppé dans `MagicMock(wraps=…)` | fixture `cross_encoder` | Ne charge pas torch (plusieurs secondes et environ 1 Go). Score déterministe par mot-clé, et appels inspectables. |
| Embedder (bge-m3) | `FakeEmbedder`, enveloppé dans `MagicMock(wraps=…)` | fixture `embedder` | Même raison. Vecteurs fixes de petite dimension. |
| Session SQLAlchemy async (PostgreSQL) | `mock_session()` (`AsyncMock` : `commit`, `execute`, `refresh`…) | fixture `db_session` | Pas de PostgreSQL. On peut faire échouer une écriture précise : `commit.side_effect = [None, OSError]`. |
| Lifespan FastAPI | `create_app(services)` reçoit des `AppServices` déjà construits. Le vrai lifespan est testé à part avec `load_services` remplacé. | fixtures `services`, `app`, `client` | `httpx.ASGITransport` ne lance pas le lifespan, et le vrai lifespan chargerait les modèles. |
| `sentence_transformers`, `transformers`, `mistralai`, `ragas`, `openai` | Faux modules injectés via `monkeypatch.setitem(sys.modules, …)` | `test_rag_engine.py`, `test_ingest.py`, `test_llm.py`, `test_evaluate_rag.py` | Teste les fonctions de chargement des modèles et les adaptateurs sans rien installer ni télécharger. |
| PyMuPDF `find_tables()` | `FakePage` / `FakeTable` | `tests/test_pdf_loader.py` | ≈ 1,5 s par document. La logique (ordre, cadre de page pris pour un tableau, blocs vides) reste couverte vite. |
| Réseau | Fixture autouse `no_external_network` | `backend/tests/conftest.py` | Un appel réseau oublié fait échouer le test au lieu de passer en silence. |

Les doublures sont définies une seule fois : `fakes.py` pour le RAG, `api_fakes.py` pour l'API, `rag_fakes.py` pour les scripts. `conftest.py` les expose en fixtures, et les tests n'en recopient aucune.

## 4. Couverture par module

`pytest -q --cov --cov-report=term-missing` : 2 096 instructions, 1 non couverte, **99,95 %**.

| Module | Instr. | Couv. | Module | Instr. | Couv. |
|---|---:|---:|---|---:|---:|
| `app/__init__.py` | 5 | 100 % | `app/services/container.py` | 58 | 100 % |
| `app/api/chat.py` | 109 | 100 % | `app/services/embeddings.py` | 15 | 100 % |
| `app/api/conversations.py` | 18 | 100 % | `app/services/llm.py` | 58 | 100 % |
| `app/api/deps.py` | 12 | 100 % | `app/services/rag_engine.py` | 107 | 100 % |
| `app/api/pharmacies.py` | 20 | 100 % | `app/services/reranker.py` | 31 | 100 % |
| `app/api/system.py` | 33 | 100 % | `app/services/retrieval.py` | 138 | 100 % |
| `app/core/config.py` | 37 | 100 % | `scripts/benchmark_chunking.py` | 165 | 100 % |
| `app/db/models.py` | 47 | 100 % | `scripts/build_golden_json.py` | 62 | 100 % |
| `app/db/repository.py` | 40 | 100 % | `scripts/check_golden.py` | 118 | 100 % |
| `app/db/session.py` | 20 | 100 % | `scripts/chunking.py` | 129 | 99 % |
| `app/main.py` | 35 | 100 % | `scripts/config.py` | 16 | 100 % |
| `app/models.py` | 53 | 100 % | `scripts/evaluate_rag.py` | 244 | 100 % |
| `app/schemas.py` | 119 | 100 % | `scripts/ingest.py` | 140 | 100 % |
| | | | `scripts/pdf_loader.py` | 77 | 100 % |
| | | | `scripts/preview_chunks.py` | 44 | 100 % |
| | | | `scripts/rag_hybrid_poc.py` | 99 | 100 % |
| | | | `scripts/search_test.py` | 47 | 100 % |

**La ligne non couverte** est `scripts/chunking.py:152`, le découpeur compté en tokens (`from_huggingface_tokenizer`). LangChain exige un vrai `PreTrainedTokenizerBase` de transformers, donc cette ligne n'est exécutée que par les tests `slow`. `pytest -m slow --cov` la couvre.

**Exclusion de couverture.** Il n'y en a qu'une : `if __name__ == "__main__":` (`exclude_also` dans `[tool.coverage.report]`). Ces blocs ne font qu'appeler `sys.exit(main())`, et `main()` est testé directement avec des arguments. Aucun autre code n'est exclu. Le chargement des vrais modèles est lui-même couvert, à travers les faux modules.

## 5. Temps d'exécution

| Commande | Tests | Durée annoncée par pytest | Durée réelle |
|---|---:|---:|---:|
| `pytest -q` | 247 | 1,8 à 2,0 s | ≈ 4,5 s |
| `pytest -q --cov --cov-report=term-missing` | 247 | ≈ 5,1 s | |
| `pytest -q backend/tests` | 121 | 0,9 s | |
| `pytest -q tests` | 126 | 1,7 s | |
| `pytest -m slow` | 9 | 84,8 s | |

Mesures sur Windows 11, Python 3.12.10, poste de développement. La durée réelle a été mesurée avec `Measure-Command`.

## 6. Tests lents

```bash
pytest -m slow             # seulement les 9 tests lents (≈ 1 min 25)
pytest -m "slow or not slow"   # toute la suite
```

Prérequis :

- les PDF dans `data/raw/` ;
- le tokenizer `BAAI/bge-m3`, téléchargé au premier lancement (réseau requis une fois, ensuite en cache Hugging Face).

Le marqueur est déclaré dans `[tool.pytest.ini_options].markers`. La liste des tests lents :

| Test | Contenu |
|---|---|
| `test_check_golden.py::test_real_golden_dataset_matches_real_pdfs` | Vérifie que chaque rubrique attendue du Golden Dataset existe dans les vrais PDF (≈ 80 s). |
| `test_check_golden.py::test_chunk_pdfs_with_pymupdf` | Extraction et découpage de vrais PDF. |
| `test_ingest.py::test_token_length_fn_with_a_real_transformers_tokenizer` | Comptage de tokens avec le vrai tokenizer. |
| `test_ingest.py::test_dry_run_end_to_end_with_real_pdfs_and_transformers_tokenizer` | Ingestion à blanc de bout en bout. |
| `test_pdf_loader.py` (5 tests) | Détection de tableaux par PyMuPDF sur des PDF générés. |

## 7. Limites

- **Déconnexion du client pendant le flux SSE.** `httpx.ASGITransport` met la réponse entière en mémoire et ne peut pas simuler un client qui part au milieu. Le test `test_client_disconnect_stops_generation_and_keeps_partial_answer` passe donc par le générateur d'événements `chat_events`. Il annule la tâche qui le consomme après le premier jeton, comme le fait sse-starlette quand le client se déconnecte, et vérifie :
  - que la génération s'arrête ;
  - que le flux Mistral est fermé ;
  - que la réponse partielle est enregistrée avec le statut `interrupted`.

  La couche réseau d'uvicorn n'est pas testée.
- **Pas de vrai PostgreSQL ni de vrai Qdrant serveur.** Les requêtes SQL passent par des `AsyncMock`. Le SQL généré par SQLAlchemy (contraintes, jointures, dialecte asyncpg) n'est pas exécuté. Un test d'intégration avec des conteneurs dans le job CI Docker (partie B) comblerait ce manque.
- **Pas de vrai modèle en CI.** La qualité de la recherche et des réponses n'est pas vérifiée par `pytest`. Elle relève de `scripts/benchmark_chunking.py` et `scripts/evaluate_rag.py`, lancés à la main avec la clé Mistral.
- **Une couverture élevée ne prouve pas la qualité.** Les 99,95 % disent que chaque ligne est exécutée, pas que chaque cas métier est vérifié. Les cas importants ont des assertions explicites : ordre SSE, refus hors contexte, statut `interrupted`, médicament inconnu.
- **Durée réelle.** Elle reste au-dessus de 3 s (≈ 4,5 s) à cause des imports de qdrant_client, fastapi, sqlalchemy, langchain et pymupdf, voir la section 1.
- **Hors du périmètre de cette partie.** `.env.example` contient encore `LOG_LEVEL`, alors que la variable a été retirée de `scripts/config.py` parce qu'elle n'était jamais lue. C'est sans effet, et il reste à la retirer du fichier.
- **Typage.** mypy est strict sur `backend/app`. Sur `scripts/`, il est non strict mais sans erreur : la vérification des fonctions non annotées est désactivée. `rank_bm25`, `ragas` et `openai` n'ont pas de stubs (`ignore_missing_imports`), ce qui fait que leurs types valent `Any`.
