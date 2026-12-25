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
