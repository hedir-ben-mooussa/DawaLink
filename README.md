# DawaLink — Assistant RAG sur les notices de médicaments

## API

Backend FastAPI asynchrone (`backend/app/`) : recherche hybride bge-m3 + BM25 (fusion RRF), reranking
cross-encoder optionnel, réponse citée par un LLM (Groq par défaut, Mistral en option) en streaming
SSE, historique PostgreSQL, disponibilité en pharmacie. Documentation interactive :
<http://localhost:8000/docs>. Contrat détaillé pour le frontend : `docs/contrat_api_frontend.md`.

### Lancement

```bash
docker compose up -d                   # Qdrant + PostgreSQL
pip install -r requirements.txt -r backend/requirements.txt
uvicorn backend.app.main:app --reload  # depuis la racine du dépôt (ou : cd backend && uvicorn app.main:app)
```

Configuration lue dans `.env` (voir `.env.example`) : `QDRANT_COLLECTION_NAME`, `DATABASE_URL`,
`CORS_ORIGINS` (défaut `["http://localhost:3000"]`), et les variables du LLM et du reranker :

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | `groq` (API compatible OpenAI, offre gratuite) ou `mistral` |
| `LLM_MODEL` | `openai/gpt-oss-120b` (`mistral-small-latest` si `LLM_PROVIDER=mistral`) | Modèle générateur. Secours chez Groq : `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` |
| `LLM_REASONING_EFFORT` | `low` | Effort de raisonnement des modèles gpt-oss (`low`, `medium` ou `high`). `low` limite le délai du premier token. Le raisonnement n'est jamais envoyé au frontend |
| `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT_S` | `0.1`, `1024`, `60` | Génération. Chez Groq, `LLM_MAX_TOKENS` compte aussi le raisonnement |
| `LLM_RATE_LIMIT_MAX_WAIT_S` | `10` | HTTP 429 : un seul nouvel essai après `Retry-After`, avec une attente plafonnée à cette valeur, puis un événement `error` |
| `GROQ_API_KEY`, `GROQ_BASE_URL` | —, `https://api.groq.com/openai/v1` | Accès à Groq |
| `MISTRAL_API_KEY` | — | Accès à Mistral (`LLM_PROVIDER=mistral`) |
| `RAGAS_JUDGE_MODEL` | `openai/gpt-oss-20b` | Juge de `scripts/evaluate_rag.py`. Chez Groq, il a son propre quota gratuit, distinct de celui du générateur |
| `RERANK_ENABLED`, `RERANKER_MODEL_NAME` | `false`, `BAAI/bge-reranker-v2-m3` | Cross-encoder sur les 20 candidats fusionnés. Désactivé par défaut : v2-m3 améliore le MRR (0,922 → 0,950), mais coûte environ 65 s par question sur CPU (`docs/fiche_evaluation_ia.md`) |

Au démarrage, le lifespan charge une seule fois :
- bge-m3 ;
- le reranker, s'il est activé ;
- l'index BM25, lu dans Qdrant ;
- les clients Qdrant et LLM ;
- le pool PostgreSQL.

Il crée ensuite les tables `conversations`, `messages` et `citations` si besoin. Les tables `pharmacie`
et `stock` de `db/init` ne sont pas modifiées. Le premier démarrage télécharge les modèles (environ
3,7 Go) ; ensuite, il faut compter environ 1 min sur CPU.

Offre gratuite de Groq, mesurée le 25/12/2026 dans les en-têtes `x-ratelimit-*` : **100 requêtes par
jour et 8 000 tokens par minute, pour chaque modèle**. Une question RAG (5 extraits de 1024 tokens)
consomme environ 6 000 tokens : il faut compter **environ une question par minute**.

### Endpoints

| Méthode | Chemin | Rôle |
| --- | --- | --- |
| GET | `/health` | État de Qdrant (collection, points), PostgreSQL, modèles chargés, version |
| POST | `/api/v1/chat/stream` | Question → réponse citée en streaming (Server-Sent Events) |
| POST | `/api/v1/chat` | Même chose, réponse complète en JSON |
| GET | `/api/v1/conversations/{id}` | Historique : questions, réponses, citations, latences |
| GET | `/api/v1/pharmacies/availability?medicament=…&ville=…` | Stock du médicament par pharmacie |

Corps de `/chat` et `/chat/stream` :

```json
{"question": "L'ibuprofène est-il autorisé pendant la grossesse ?", "medicament": "ibuprofene",
 "category": "rcp", "session_id": "3f1c2a4e-8b7d-4c1e-9f0a-2b3c4d5e6f70"}
```

`question` : 3 à 1000 caractères. `medicament` (optionnel) : `amoxicilline`, `ibuprofene`,
`metformine`, `omeprazole` ou `paracetamol` (accents et majuscules acceptés). `category` (optionnel) :
`rcp` ou `notice`. `session_id` (optionnel) : conversation à poursuivre ; sans lui, une conversation est
créée et son id est renvoyé dans l'événement `done`. Requête invalide → HTTP 422.

### Événements SSE

Chaque événement est une ligne `data: <JSON>` suivie d'une ligne vide, dans cet ordre :

| `type` | Champs | Moment |
| --- | --- | --- |
| `status` | `message` | « Recherche hybride... », puis « Génération de la réponse... » |
| `sources` | `citations` : liste de `{index, doc_id, source, medicament, category, rubrique, page, content, rerank_score}` | Après la recherche |
| `token` | `content` | Chaque morceau de réponse |
| `done` | `sources`, `session_id`, `message_id`, `ttft_ms`, `latency_ms` (recherche + reranking), `total_latency_ms`, `confidence` (meilleur score du reranker, absent si `RERANK_ENABLED=false`), `refused` | Fin |
| `error` | `message` | Remplace `done` en cas d'échec du LLM (clé refusée, 429 après un nouvel essai, délai dépassé…) |

Les réponses citent les extraits `[1]`…`[5]` de `sources`. Si le client se déconnecte, la génération
s'arrête et la réponse partielle est enregistrée avec le statut `interrupted`.

### Exemples curl

```bash
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "L'\''ibuprofène est-il autorisé pendant la grossesse ?", "medicament": "ibuprofene"}'

curl http://localhost:8000/health
curl http://localhost:8000/api/v1/conversations/<session_id>
curl "http://localhost:8000/api/v1/pharmacies/availability?medicament=ibuprofene"
```

D'autres requêtes, dont les cas d'erreur, sont dans `backend/api_tests.http`.

## Frontend

Application Next.js 16 (App Router) + TypeScript strict + Tailwind CSS 4, dans `frontend/`.

### Installation et lancement

Prérequis : Node.js 20.19 ou plus récent, et le backend lancé (voir « API » ci-dessus).

```bash
cd frontend
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev                        # http://localhost:3000
```

Production : `npm run build && npm start`. Contrôles : `npm run lint`, `npx tsc --noEmit`.
Le backend doit autoriser l'origine du frontend (`CORS_ORIGINS`, défaut `["http://localhost:3000"]`).

### Fonctionnement

- **Streaming SSE** : `src/hooks/useChatStream.ts` envoie la question en POST à `/api/v1/chat/stream`
  avec `@microsoft/fetch-event-source` et traite les événements `status`, `sources`, `token`, `done`,
  `error`. Les tokens s'accumulent dans un tampon (`useRef`) recopié à l'écran toutes les 50 ms : un
  rendu par intervalle, pas un par token, et seule la bulle en cours est re-rendue.
- **Stop** : coupe la connexion tout de suite (`AbortController`) ; le serveur arrête la génération et
  enregistre la réponse partielle (statut `interrupted`). Pas de reconnexion automatique.
- **Mise en forme** : le gras (`**…**`) et les listes à tirets ou numérotées de la réponse sont rendus
  par `MessageContent`, en éléments React, sans HTML brut. Pendant le streaming, un `**` pas encore
  fermé n'est pas affiché.
- **Citations** : les références `[1]`…`[5]` de la réponse deviennent des pastilles cliquables, qui
  restent collées à leur ponctuation. Elles ouvrent le volet *SourceDrawer* : texte complet de
  l'extrait, document (RCP / notice), rubrique, page, et score du reranker s'il est activé.
- **Indicateurs** (*AnalyticsBar*) : délai du premier token (TTFT), latence totale (dont recherche +
  reranking), jauge de confiance = score moyen du reranker sur les sources de la réponse. Sans
  reranker (`RERANK_ENABLED=false`), elle affiche « Non disponible (reranker désactivé) », avec une
  info-bulle explicative. Pour une
  réponse arrêtée, les durées sont mesurées dans le navigateur.
- **Médicament** : filtre la recherche (5 médicaments du corpus ou « tous ») et affiche la
  disponibilité en pharmacie (`/api/v1/pharmacies/availability`).
- Les erreurs (serveur injoignable, requête refusée, erreur du LLM) s'affichent dans la conversation.
- Mention permanente : « Ne remplace pas l'avis d'un professionnel de santé ».

### Captures

| Réponse en cours de streaming | Source ouverte (SourceDrawer) | Indicateurs |
| --- | --- | --- |
| ![Réponse en cours](docs/screenshots/streaming.png) | ![SourceDrawer](docs/screenshots/source-drawer.png) | ![Indicateurs](docs/screenshots/analytics.png) |

## Déploiement (S7)

`docker-compose.prod.yml` lance toute l'application : Qdrant, PostgreSQL, backend et frontend. Seuls
les ports 3000 (interface) et 8000 (API) sont publiés. Le compose réutilise les volumes existants
(collection Qdrant, base, cache des modèles) sans jamais les supprimer.

```bash
docker compose stop                                        # arrête le compose de dev (pas « down -v »)
docker compose -f docker-compose.prod.yml up -d --build    # → http://localhost:3000
docker compose -f docker-compose.prod.yml stop && docker compose start   # retour au dev
```

Prérequis, variables de `.env`, mesures, dépannage (ports occupés, quota Groq 429, clé absente,
`LLM_PROVIDER=mistral` → 402, premier démarrage lent) et limites : `docs/deploiement.md`.

## CI & Docker

[![CI](https://github.com/hedir-ben-mooussa/DawaLink/actions/workflows/ci.yml/badge.svg)](https://github.com/hedir-ben-mooussa/DawaLink/actions/workflows/ci.yml)

### Intégration continue (GitHub Actions)

`.github/workflows/ci.yml` tourne à chaque pull request et à chaque push sur `main`. Il peut aussi
être lancé à la main (*Run workflow*). Un nouveau push sur la même branche annule l'exécution en cours.

| Job | Environnement | Vérifications |
| --- | --- | --- |
| **backend** (≤ 20 min) | Ubuntu, Python 3.12, cache pip, torch CPU | `ruff check .` · `ruff format --check .` · `mypy` (strict sur `backend/app`) · `pytest -q --cov --cov-report=term-missing` (échoue sous 80 % de couverture, `fail_under` dans `pyproject.toml`) |
| **frontend** (≤ 15 min, si `frontend/package.json` existe) | Ubuntu, Node 20, cache npm | `npm ci` · `npm run lint` · `npx tsc --noEmit` · `npm run build` |

La CI n'utilise **aucun secret**. Les tests n'appellent ni Groq, ni Mistral, ni Qdrant, ni PostgreSQL, ni Hugging
Face (doublures et fixture qui bloque le réseau, voir `docs/rapport_tests.md`). Les tests `slow` (vrais
modèles et PDF) et l'évaluation Ragas restent hors CI.

### Images Docker

Les deux Dockerfiles sont à la racine, et le contexte de build est le dépôt (`.dockerignore` exclut
`.env`, `.git`, les venv, `node_modules`, `.next`, `data/raw`, `data/processed`, `docs` et les caches).

```bash
# Backend : multi-stage, torch CPU, dépendances d'exécution seules, utilisateur non root (UID 10001)
docker build -f Dockerfile.backend -t dawalink-backend .

# Frontend : Next.js standalone sur node:20-alpine, utilisateur non root (UID 10001)
# NEXT_PUBLIC_API_URL est l'URL du backend vue par le navigateur ; elle est figée au build.
docker build -f Dockerfile.frontend --build-arg NEXT_PUBLIC_API_URL=http://localhost:8000 -t dawalink-frontend .
```

Lancement, avec Qdrant et PostgreSQL démarrés par `docker compose up -d`. Le réseau du compose
s'appelle `<dossier>_backend-net` (ici `projets_backend-net`, voir `docker network ls`). Dans un
conteneur, `localhost` désigne le conteneur lui-même : les hôtes sont les noms de services `qdrant` et
`db`.

```bash
docker volume create dawalink_models      # cache Hugging Face (HF_HOME=/models), hors de l'image

docker run -d --name dawalink-backend --env-file .env \
  -e QDRANT_HOST=qdrant \
  -e DATABASE_URL=postgresql://<user>:<mot_de_passe>@db:5432/<base> \
  --network projets_backend-net -v dawalink_models:/models -p 8000:8000 dawalink-backend

docker run -d --name dawalink-frontend -p 3000:3000 dawalink-frontend
```

- Les modèles (bge-m3 et bge-reranker-base, environ 3,3 Go de poids) ne sont **pas** dans l'image. Ils sont
  téléchargés au premier démarrage dans le volume `dawalink_models`, puis relus depuis ce volume aux
  démarrages suivants. Pour éviter ce téléchargement, on peut copier un cache local dans le volume, en
  donnant les fichiers à l'UID 10001.
- `HEALTHCHECK` : `GET /health` toutes les 30 s, avec 300 s de grâce au démarrage (chargement des
  modèles sur CPU). `docker ps` affiche `healthy` une fois l'API prête.
- `docker stop` déclenche l'arrêt propre du lifespan (fermeture des clients LLM, Qdrant et PostgreSQL).

### Tailles mesurées (25/12/2026)

| Image | Taille | Détail |
| --- | ---: | --- |
| `dawalink-backend` | **1,82 Go** | python:3.12-slim + venv de 1,3 Go, dont **torch 2.16 CPU : 797 Mo**, scipy 93 Mo, transformers 62 Mo, scikit-learn 27 Mo, numpy 45 Mo |
| `dawalink-frontend` | **282 Mo** | node:20-alpine + serveur standalone Next.js 16 |

L'objectif de la fiche (< 350 Mo pour le backend) **n'est pas atteignable avec torch** : la seule roue
CPU de torch dépasse déjà 350 Mo une fois installée. Pistes, non implémentées :

1. **ONNX Runtime à la place de torch** (environ 50 Mo). Exporter bge-m3 et bge-reranker-base en ONNX
   (`optimum`), puis les servir par `onnxruntime` et `tokenizers`. Cela supprime torch,
   sentence-transformers, transformers, scipy et scikit-learn ; l'image passerait autour de 250 à 300 Mo.
2. **fastembed** (Qdrant) : embeddings et rerankers en ONNX, sans torch. À vérifier : que bge-m3 dense
   et un cross-encoder équivalent au reranker sont disponibles, et que les scores ne bougent pas
   (relancer `scripts/evaluate_rag.py`).
3. **Quantification int8** des modèles ONNX : plus petit volume, inférence CPU plus rapide. La qualité
   est à revalider sur le Golden Dataset.
4. Ou sortir l'inférence dans un service séparé (Text Embeddings Inference). L'API redevient légère,
   mais il y a un conteneur de plus.
