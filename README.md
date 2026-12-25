# DawaLink — Assistant RAG sur les notices de médicaments

## API

Backend FastAPI asynchrone (`backend/app/`) : recherche hybride bge-m3 + BM25 (fusion RRF), reranking
cross-encoder, réponse citée par Mistral en streaming SSE, historique PostgreSQL, disponibilité en
pharmacie. Documentation interactive : <http://localhost:8000/docs>.

### Lancement

```bash
docker compose up -d                   # Qdrant + PostgreSQL
pip install -r requirements.txt -r backend/requirements.txt
uvicorn backend.app.main:app --reload  # depuis la racine du dépôt (ou : cd backend && uvicorn app.main:app)
```

Configuration lue dans `.env` (voir `.env.example`) : `QDRANT_COLLECTION_NAME`, `DATABASE_URL`,
`MISTRAL_API_KEY`, `LLM_MODEL`, `RERANKER_MODEL_NAME`, `CORS_ORIGINS` (défaut `["http://localhost:3000"]`).
Au démarrage, le lifespan charge une seule fois bge-m3, le reranker, l'index BM25 (lu dans Qdrant),
les clients Qdrant et Mistral et le pool PostgreSQL, puis crée les tables `conversations`, `messages`
et `citations` si besoin (les tables `pharmacie` et `stock` de `db/init` ne sont pas modifiées).
Le premier démarrage télécharge les modèles (~3,7 Go) ; ensuite, compter ~1 min sur CPU.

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
| `done` | `sources`, `session_id`, `message_id`, `ttft_ms`, `latency_ms` (recherche + reranking), `total_latency_ms`, `confidence` (meilleur score du reranker), `refused` | Fin |
| `error` | `message` | Remplace `done` en cas d'échec du LLM |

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
- **Citations** : les références `[1]`…`[5]` de la réponse deviennent des pastilles cliquables qui ouvrent
  le volet *SourceDrawer* : texte complet de l'extrait, document (RCP / notice), rubrique, page, score
  du reranker.
- **Indicateurs** (*AnalyticsBar*) : délai du premier token (TTFT), latence totale (dont recherche +
  reranking), jauge de confiance = score moyen du reranker sur les sources de la réponse. Pour une
  réponse arrêtée, les durées sont mesurées dans le navigateur.
- **Médicament** : filtre la recherche (5 médicaments du corpus ou « tous ») et affiche la
  disponibilité en pharmacie (`/api/v1/pharmacies/availability`).
- Les erreurs (serveur injoignable, requête refusée, erreur du LLM) s'affichent dans la conversation.
- Mention permanente : « Ne remplace pas l'avis d'un professionnel de santé ».

### Captures

| Réponse en cours de streaming | Source ouverte (SourceDrawer) | Indicateurs |
| --- | --- | --- |
| ![Réponse en cours](docs/screenshots/streaming.png) | ![SourceDrawer](docs/screenshots/source-drawer.png) | ![Indicateurs](docs/screenshots/analytics.png) |
