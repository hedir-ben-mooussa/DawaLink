# DawaLink

> **Assistant RAG pour pharmaciens** : des réponses en français, fondées sur les RCP et notices officiels de l’ANSM, avec chaque phrase reliée à sa source.

**Projet M2 · IA, Big Data & BI** — Ahmed · Hedir Ben Moussa · Nour · Roua

> [!WARNING]
> DawaLink est un projet académique. **Il ne remplace pas l’avis d’un professionnel de santé.**

---

## Sommaire

1. [Présentation](#présentation)
2. [Fonctionnalités](#fonctionnalités)
3. [Architecture](#architecture)
4. [Stack technique](#stack-technique)
5. [Résultats mesurés](#résultats-mesurés)
6. [Démarrage rapide](#démarrage-rapide)
7. [Configuration](#configuration)
8. [API](#api)
9. [Qualité : tests et CI](#qualité--tests-et-ci)
10. [Déploiement Docker](#déploiement-docker)
11. [Structure du dépôt](#structure-du-dépôt)
12. [Organisation de l’équipe](#organisation-de-léquipe)
13. [Limites et pistes](#limites-et-pistes)
14. [Documentation détaillée](#documentation-détaillée)

---

## Présentation

Pour vérifier une posologie, une contre-indication ou une conduite à tenir en cas de surdosage, un pharmacien doit chercher dans des PDF de plus de dix pages. **DawaLink** lui permet de poser sa question en langage naturel et d’obtenir une réponse courte, **citée** et **vérifiable** en un clic.

| | |
|---|---|
| **Corpus** | 10 PDF de l’ANSM : le RCP et la notice de 5 médicaments |
| **Médicaments** | amoxicilline · ibuprofène · metformine · oméprazole · paracétamol |
| **Principe** | RAG (*Retrieval-Augmented Generation*) : on cherche d’abord les passages pertinents, puis le modèle répond **uniquement** à partir d’eux |

---

## Fonctionnalités

- **Questions en français**, avec filtre par médicament et par type de document (RCP ou notice).
- **Réponse en streaming** : le texte s’affiche mot par mot (Server-Sent Events), avec un bouton **Stop**.
- **Citations cliquables** `[1]`…`[5]` : chaque pastille ouvre l’extrait exact, avec le document, la rubrique et la page.
- **Refus explicite** : si l’information n’est pas dans les documents, l’assistant le dit au lieu d’inventer.
- **Indicateurs de performance** pour chaque réponse : premier token (TTFT), latence totale, temps de recherche.
- **Disponibilité en pharmacie** : stock du médicament choisi et pharmacies de garde *(données de démonstration)*.
- **Historique** des conversations, réponses et citations dans PostgreSQL.

---

## Architecture

```mermaid
flowchart LR
    U[Interface Next.js] -->|question| API[Backend FastAPI]
    API --> D[Recherche dense<br/>bge-m3 + Qdrant]
    API --> S[Recherche BM25<br/>mots-clés]
    D --> F[Fusion RRF<br/>top-5 extraits]
    S --> F
    F --> L[LLM Groq<br/>gpt-oss-120b]
    L -->|streaming SSE| U
    API <--> PG[(PostgreSQL<br/>historique + stocks)]
```

**Ingestion (hors ligne)** : 10 PDF ANSM → extraction PyMuPDF (texte et tableaux) → découpage par rubrique → embeddings bge-m3 → 357 vecteurs dans Qdrant.

**Parcours d’une question**

1. La question est transformée en vecteur par **bge-m3** et comparée aux 357 morceaux dans **Qdrant** (top-20).
2. En parallèle, **BM25** cherche les morceaux qui contiennent les mêmes mots (top-20).
3. Les deux listes sont fusionnées par **RRF** (k = 60) ; les 5 meilleurs extraits sont gardés.
4. **gpt-oss-120b** (Groq) rédige la réponse à partir de ces extraits uniquement, en les citant.
5. **FastAPI** diffuse la réponse en streaming ; l’échange et ses citations sont enregistrés dans **PostgreSQL**.

---

## Stack technique

| Couche | Technologies |
|---|---|
| **Données** | PyMuPDF · découpage par rubrique (1024 / 128 tokens) · Golden Dataset de 30 questions |
| **Recherche** | bge-m3 (sentence-transformers) · Qdrant 1.12 · BM25 (rank-bm25) · fusion RRF |
| **Reranking** *(optionnel)* | bge-reranker-v2-m3 (désactivé par défaut, voir [Résultats](#résultats-mesurés)) |
| **Génération** | Groq `openai/gpt-oss-120b` (par défaut) · Mistral (option) |
| **Backend** | Python 3.12 · FastAPI asynchrone · Pydantic v2 · SSE · SQLAlchemy 2 + asyncpg |
| **Frontend** | Next.js 16 · React · TypeScript strict · Tailwind CSS |
| **Bases** | Qdrant (vecteurs) · PostgreSQL (historique, stocks) |
| **Qualité** | pytest · pytest-cov · ruff · mypy strict · ESLint |
| **Évaluation** | Recall@k · MRR · Ragas (juge `openai/gpt-oss-20b`) |
| **DevOps** | Docker multi-stage · Docker Compose · GitHub Actions |

---

## Résultats mesurés

### Recherche — 30 questions du Golden Dataset

| Configuration | Recall@1 | Recall@5 | MRR | Reranking (CPU) |
|---|---:|---:|---:|---:|
| Dense seul (bge-m3) | 86,7 % | 96,7 % | 0,896 | — |
| **Hybride RRF (retenu)** | **90,0 %** | **96,7 %** | **0,922** | — |
| + bge-reranker-base | 73,3 % | 93,3 % | 0,828 | 14,4 s |
| + bge-reranker-v2-m3 | 90,0 % | 100 % | 0,950 | 64,6 s |

Objectif de Recall@5 ≥ 80 % atteint par toutes les configurations. Le reranker v2-m3 est le plus précis mais coûte environ **65 s par question sur CPU** : il est désactivé par défaut (`RERANK_ENABLED=false`).

### Découpage des documents

| Réglage (taille / chevauchement) | Morceaux | Recall@5 | MRR |
|---|---:|---:|---:|
| 256 / 32 | 550 | 90,0 % | 0,883 |
| 512 / 64 | 408 | 93,3 % | 0,869 |
| **1024 / 128 (retenu)** | **357** | **96,7 %** | **0,896** |

### Génération — Ragas (8 questions sur 30, quota gratuit)

| Métrique | Score | Objectif |
|---|---:|---|
| Context recall | **1,00** | ≥ 0,80 ✔ |
| Context precision | 0,88 | — |
| Faithfulness | 0,82 | ≥ 0,85 (non atteint) |
| Answer relevancy | 0,72 | ≥ 0,80 (non atteint) |

Aucune information inventée relevée : la fidélité est surtout pénalisée par la phrase de prudence finale, que le juge ne trouve pas dans les extraits.

### Latence

| Mesure (médiane) | Valeur |
|---|---:|
| Part de Groq (sources → premier token) | 0,5 s |
| Premier token, modèle chaud (exécution locale) | ≈ 1 s |
| Premier token, stack Docker (VM de 3,7 Go) | ≈ 5 s |

L’objectif de 800 ms n’est pas atteint sur CPU : le goulot est l’embedding de la question par bge-m3, pas le LLM.

---

## Démarrage rapide

### Prérequis

- Docker Desktop
- Python **3.12**
- Node.js **20**
- Une clé API **Groq** gratuite ([console.groq.com](https://console.groq.com))

### 1. Installation

```bash
git clone https://github.com/hedir-ben-mooussa/DawaLink.git
cd DawaLink

cp .env.example .env              # puis renseigner GROQ_API_KEY (jamais dans Git)

python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash) — sous Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt -r backend/requirements.txt
```

### 2. Bases de données

```bash
docker compose up -d               # Qdrant (6333) + PostgreSQL (5432)
```

### 3. Ingestion des documents (une seule fois)

```bash
python scripts/ingest.py --collection dawalink_notices_1024 --chunk-size 1024 --chunk-overlap 128 --recreate
```

### 4. Backend

```bash
uvicorn backend.app.main:app --port 8000
```

Attendre la ligne `DawaLink prêt (collection dawalink_notices_1024)`, puis vérifier <http://localhost:8000/health>.

### 5. Frontend

```bash
cd frontend
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev
```

L’application est disponible sur **<http://localhost:3000>**.

### Interfaces utiles

| Interface | Adresse |
|---|---|
| Application | <http://localhost:3000> |
| Documentation de l’API (Swagger) | <http://localhost:8000/docs> |
| État du service | <http://localhost:8000/health> |
| Tableau de bord Qdrant | <http://localhost:6333/dashboard> |

---

## Configuration

Toutes les variables sont lues dans `.env` (modèle : `.env.example`).

| Variable | Défaut | Rôle |
|---|---|---|
| `QDRANT_COLLECTION_NAME` | `dawalink_notices_1024` | Collection de vecteurs utilisée |
| `DATABASE_URL` | — | Connexion PostgreSQL |
| `LLM_PROVIDER` | `groq` | `groq` ou `mistral` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Modèle générateur |
| `LLM_REASONING_EFFORT` | `low` | Effort de raisonnement (limite le délai du premier token) |
| `GROQ_API_KEY` | — | Clé Groq |
| `MISTRAL_API_KEY` | — | Clé Mistral (si `LLM_PROVIDER=mistral`) |
| `RERANK_ENABLED` | `false` | Active le reranker cross-encoder |
| `RERANKER_MODEL_NAME` | `BAAI/bge-reranker-v2-m3` | Modèle du reranker |
| `RAGAS_JUDGE_MODEL` | `openai/gpt-oss-20b` | Juge de l’évaluation Ragas |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | Origines autorisées |

> [!IMPORTANT]
> Le fichier `.env` contient des secrets : il est ignoré par Git et ne doit jamais être partagé.

---

## API

| Méthode | Route | Rôle |
|---|---|---|
| `GET` | `/health` | État de Qdrant, PostgreSQL et des modèles |
| `POST` | `/api/v1/chat/stream` | Question → réponse citée en streaming (SSE) |
| `POST` | `/api/v1/chat` | Question → réponse complète (JSON) |
| `GET` | `/api/v1/conversations/{id}` | Historique d’une conversation |
| `GET` | `/api/v1/pharmacies/availability?medicament=…` | Stock d’un médicament par pharmacie |

**Exemple de requête**

```json
{
  "question": "L'ibuprofène est-il autorisé pendant la grossesse ?",
  "medicament": "ibuprofene"
}
```

**Événements du flux SSE**, dans cet ordre :

| Type | Contenu |
|---|---|
| `status` | Étape en cours (« Recherche hybride… », « Génération de la réponse… ») |
| `sources` | Les 5 extraits : document, rubrique, page, texte |
| `token` | Un morceau de la réponse |
| `done` | Sources, identifiants, TTFT, latences, indicateur de refus |
| `error` | Message lisible en cas d’échec (remplace `done`) |

Contrat complet : [`docs/contrat_api_frontend.md`](docs/contrat_api_frontend.md).

---

## Qualité : tests et CI

| Indicateur | Valeur |
|---|---:|
| Tests automatisés | **283** |
| Couverture du code | **99,92 %** (minimum imposé : 80 %) |
| ruff · mypy strict | aucune erreur |
| Jobs de CI | backend + frontend |

Les tests n’utilisent **ni réseau, ni clé API, ni Docker** : Groq, Qdrant et PostgreSQL sont remplacés par des doublures.

```bash
ruff check . && ruff format --check . && mypy && pytest -q --cov
```

**GitHub Actions** (`.github/workflows/ci.yml`) vérifie chaque Pull Request :

- **backend** : ruff, mypy, pytest avec couverture ;
- **frontend** : `npm run lint`, `npx tsc --noEmit`, `npm run build`.

Pour évaluer la recherche et les réponses :

```bash
python scripts/evaluate_rag.py --pause 25      # retrieval + génération + Ragas (reprise automatique)
python scripts/compare_rerankers.py            # comparaison des rerankers
```

---

## Déploiement Docker

`docker-compose.prod.yml` lance toute l’application en 4 conteneurs : **Qdrant**, **PostgreSQL**, **backend** et **frontend**.

```bash
docker compose stop                                        # arrêter l’environnement de dev
docker compose -f docker-compose.prod.yml up -d --build    # → http://localhost:3000
```

- Seuls les ports **3000** (interface) et **8000** (API) sont publiés ; les bases restent sur le réseau interne.
- Les modèles Hugging Face sont stockés dans un volume, hors de l’image.
- Conteneurs non root, healthchecks, redémarrage automatique.

| Image | Taille |
|---|---:|
| `dawalink-backend` | 1,84 Go (dont torch : 797 Mo) |
| `dawalink-frontend` | 282 Mo |

> [!CAUTION]
> Ne jamais utiliser `docker compose down -v` : cette commande supprime les volumes (collection Qdrant et base PostgreSQL).

Guide complet : [`docs/deploiement.md`](docs/deploiement.md).

---

## Structure du dépôt

```text
DawaLink/
├── backend/
│   ├── app/
│   │   ├── api/            # routes : chat, santé, conversations, pharmacies
│   │   ├── core/           # configuration (pydantic-settings)
│   │   ├── db/             # modèles et accès PostgreSQL
│   │   ├── services/       # recherche, reranker, LLM, moteur RAG
│   │   └── main.py         # application FastAPI
│   └── tests/
├── frontend/
│   └── src/                # app, composants, hooks, appels API
├── scripts/                # ingestion, chunking, benchmarks, évaluation
├── tests/                  # tests des scripts
├── data/
│   ├── raw/                # 10 PDF ANSM
│   └── golden/             # Golden Dataset (30 questions)
├── db/init/                # schéma et données de démonstration (pharmacies, stocks)
├── docs/                   # contrat d’API, évaluation, déploiement, rapports
├── .github/workflows/      # CI GitHub Actions
├── docker-compose.yml      # dev : Qdrant + PostgreSQL
├── docker-compose.prod.yml # prod : les 4 services
├── Dockerfile.backend
└── Dockerfile.frontend
```

---

## Organisation de l’équipe

Le projet est développé sur ce dépôt partagé, **une branche par membre** :

| Membre | Branche |
|---|---|
| Ahmed | `feature/ahmed` |
| Hedir Ben Moussa | `feature/hedir` |
| Nour | `feature/nour` |
| Roua | `feature/roua` |

**Processus** : travail sur sa branche → Pull Request vers `main` → relecture croisée par un autre membre → CI verte → merge.

---

## Limites et pistes

| Limite | Piste d’amélioration |
|---|---|
| Premier token ≈ 1 s en local, ≈ 5 s sous Docker (CPU) | Embedding sur GPU ou en ONNX int8 |
| Reranker trop lent sur CPU | Réactiver bge-reranker-v2-m3 sur GPU |
| Ragas évalué sur 8 questions (quota gratuit) | Terminer l’évaluation sur les 30 questions |
| Stocks de démonstration (4 pharmacies, 12 lignes) | Connecter le logiciel de gestion des pharmacies |
| Image backend de 1,84 Go | Remplacer torch par ONNX Runtime |
| Corpus limité à 5 médicaments | Étendre l’ingestion à d’autres RCP de l’ANSM |

---

## Documentation détaillée

| Document | Contenu |
|---|---|
| [`docs/strategie_chunking.md`](docs/strategie_chunking.md) | Stratégie de découpage et choix du réglage |
| [`docs/benchmark_chunking.md`](docs/benchmark_chunking.md) | Benchmark des 3 réglages de découpage |
| [`docs/fiche_evaluation_ia.md`](docs/fiche_evaluation_ia.md) | Évaluation complète : recherche, rerankers, Ragas, latences |
| [`docs/contrat_api_frontend.md`](docs/contrat_api_frontend.md) | Routes, événements SSE et erreurs |
| [`docs/rapport_tests.md`](docs/rapport_tests.md) | Tests, couverture et typage |
| [`docs/deploiement.md`](docs/deploiement.md) | Déploiement Docker et dépannage |

---

<p align="center"><sub>DawaLink — Projet M2 IA, Big Data & BI · 2026</sub></p>