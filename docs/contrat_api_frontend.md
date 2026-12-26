# Contrat d'API backend ↔ frontend — DawaLink

Version de l'API : **0.5.0** (`GET /health` → `version`). Base : `NEXT_PUBLIC_API_URL`, par défaut
`http://localhost:8000`. Documentation interactive, avec les schémas et les exemples : `/docs`.

Ce contrat ne dépend pas du fournisseur du LLM. Que la réponse vienne de Groq (`openai/gpt-oss-120b`,
par défaut) ou de Mistral, le frontend reçoit les mêmes routes, les mêmes événements et les mêmes
champs. Les tokens de raisonnement des modèles gpt-oss ou qwen ne sont **jamais** envoyés au
frontend : seuls les tokens de la réponse finale arrivent dans les événements `token`.

**Mise en forme des réponses (S7).** Le prompt demande du texte simple, avec des listes à tirets
(`- `) si utile et du gras (`**…**`) avec parcimonie, sans titres ni tableaux. Le contenu des
événements `token` peut donc contenir ce Markdown minimal. Le frontend le rend (gras, listes à puces
ou numérotées, paragraphes) sans HTML brut. Un `**` coupé entre deux tokens est géré pendant le
streaming. Les citations se présentent sous la forme `[n]`, `[n, m]` ou `[n][m]` ; le backend convertit
les `【n】` de gpt-oss en `[n]`.

## Routes

| Méthode | Route | Rôle | Codes |
| --- | --- | --- | --- |
| `POST` | `/api/v1/chat/stream` | Question → réponse citée, en streaming SSE | 200 (flux), 422 |
| `POST` | `/api/v1/chat` | Question → réponse citée, complète (JSON) | 200, 422, 502, 503 |
| `GET` | `/api/v1/conversations/{id}` | Historique d'une conversation | 200, 404, 422, 503 |
| `GET` | `/api/v1/pharmacies/availability?medicament=…&ville=…` | Stock du médicament par pharmacie | 200, 422, 500, 503 |
| `GET` | `/health` | État de Qdrant, de PostgreSQL et des modèles | 200 |

CORS : origines de `CORS_ORIGINS` (par défaut `["http://localhost:3000"]`), méthodes `GET`, `POST` et
`OPTIONS`.

## Requête de chat (`QueryRequest`)

Elle est identique pour `/chat/stream` et `/chat`, en JSON, et aucun autre champ n'est accepté
(`extra="forbid"`).

| Champ | Type | Contraintes |
| --- | --- | --- |
| `question` | string | 3 à 1000 caractères, une fois les espaces de début et de fin retirés |
| `medicament` | string \| null | `amoxicilline`, `ibuprofene`, `metformine`, `omeprazole` ou `paracetamol`. Accents et majuscules acceptés ; `""` vaut `null` |
| `category` | string \| null | `rcp` ou `notice` |
| `session_id` | UUID \| null | Conversation à poursuivre. Absent : une nouvelle conversation est créée |

```json
{"question": "L'ibuprofène est-il autorisé pendant la grossesse ?", "medicament": "ibuprofene"}
```

## Flux SSE de `/api/v1/chat/stream`

Réponse `text/event-stream`. Chaque événement est une ligne `data: <JSON>`. Les lignes `: ping`
(toutes les 15 s) servent à garder la connexion ouverte et doivent être ignorées. Seuls les champs
utiles à un type d'événement sont présents : les champs `null` sont omis.

Ordre normal : `status` → `sources` → `status` → `token` … `token` → `done`. En cas d'échec, `error`
remplace la suite, et c'est toujours le dernier événement.

| `type` | Champs | Sens |
| --- | --- | --- |
| `status` | `message` | Étape en cours : « Recherche hybride... », puis « Génération de la réponse... » |
| `sources` | `citations` : liste de `CitationDTO` | Extraits retenus (top-5), envoyés avant le premier token |
| `token` | `content` | Morceau de la réponse finale, à concaténer |
| `done` | `sources`, `session_id`, `message_id`, `ttft_ms`, `latency_ms`, `total_latency_ms`, `confidence`, `refused` | Fin normale. Voir ci-dessous |
| `error` | `message` | Message lisible, sans détail interne ni secret. Fin du flux |

### Champs de `done`

| Champ | Type | Sens |
| --- | --- | --- |
| `sources` | `CitationDTO[]` | Extraits de la réponse, numérotés comme les `[n]` du texte |
| `session_id` | UUID | Conversation, à renvoyer dans `session_id` pour poursuivre |
| `message_id` | UUID | Message enregistré. **Absent** si PostgreSQL est indisponible |
| `ttft_ms` | number | Délai du premier token, mesuré côté serveur depuis le début du traitement |
| `latency_ms` | number | Recherche hybride + reranking |
| `total_latency_ms` | number | Durée totale côté serveur |
| `confidence` | number | Meilleur score du reranker (de 0 à 1). **Absent** quand le reranker est désactivé (`RERANK_ENABLED=false`, le réglage par défaut) |
| `refused` | boolean | `true` : refus standard (« Je ne trouve pas cette information dans les documents fournis. ») |

Le frontend doit accepter l'absence de `confidence` et de `rerank_score`. `useChatStream` le fait déjà
(`event.confidence ?? null`). La jauge affiche alors « Non disponible (reranker désactivé) », et le volet des sources n'affiche pas de score.

### `CitationDTO`

| Champ | Type | Exemple |
| --- | --- | --- |
| `index` | int ≥ 1 | `1` (cité `[1]`) |
| `doc_id` | string | `ibuprofene_rcp` |
| `source` | string | `ibuprofene_rcp.pdf` |
| `medicament` | string | `ibuprofene` |
| `category` | string | `rcp` ou `notice` |
| `rubrique` | string | `4.6 Fertilité, grossesse et allaitement` |
| `page` | int \| absent | `12` |
| `content` | string | Texte complet de l'extrait envoyé au LLM |
| `rerank_score` | number \| absent | Score du cross-encoder (de 0 à 1). Absent sans reranker |

### Exemple

```text
data: {"type":"status","message":"Recherche hybride..."}
data: {"type":"sources","citations":[{"index":1,"doc_id":"ibuprofene_rcp","source":"ibuprofene_rcp.pdf","medicament":"ibuprofene","category":"rcp","rubrique":"4.6 Fertilité, grossesse et allaitement","page":12,"content":"…"}]}
data: {"type":"status","message":"Génération de la réponse..."}
data: {"type":"token","content":"Non. À partir du 6e mois"}
data: {"type":"token","content":", l'ibuprofène est contre-indiqué [1]."}
data: {"type":"done","sources":[…],"session_id":"…","message_id":"…","ttft_ms":1830.2,"latency_ms":1012.4,"total_latency_ms":3120.9,"refused":false}
```

### Arrêt par le client

Si le client coupe la connexion (`AbortController`), le serveur arrête la génération et ferme le flux
du LLM. La réponse partielle est enregistrée avec le statut `interrupted`. Aucun événement n'est envoyé
après la coupure.

## Erreurs

### Avant le flux (HTTP)

| Code | Quand | Corps |
| --- | --- | --- |
| 422 | Requête invalide : question vide ou trop longue, médicament ou catégorie inconnus, champ en trop, UUID invalide | `{"detail": [ … erreurs Pydantic … ]}` |
| 503 | `/chat` : clé API du fournisseur absente. `/conversations` et `/pharmacies` : base indisponible | `{"detail": "GROQ_API_KEY absente : génération impossible."}` |
| 502 | `/chat` : erreur du LLM | `{"detail": "<message ci-dessous>"}` |
| 404 | Conversation inconnue | `{"detail": "Conversation introuvable."}` |
| 500 | Stock : données de `db/init` non conformes | `{"detail": "Données de stock invalides."}` |

### Pendant le flux (événement `error`)

Le flux a déjà répondu 200 : les erreurs arrivent donc sous forme d'événement.

| Cause | `message` |
| --- | --- |
| Clé absente | `GROQ_API_KEY absente : génération impossible.` (`MISTRAL_API_KEY` si `LLM_PROVIDER=mistral`) |
| HTTP 401 / 403 | `Le service de génération refuse la clé API (HTTP 401).` |
| HTTP 402 (Mistral sans abonnement) | `Le service de génération n'a pas d'abonnement actif (HTTP 402).` |
| HTTP 429, après **un** nouvel essai automatique (attente `Retry-After`, au plus `LLM_RATE_LIMIT_MAX_WAIT_S` = 10 s) | `Limite de débit du service de génération atteinte (HTTP 429), même après un nouvel essai : réessayez dans une minute.` |
| Autre 4xx | `Le service de génération a refusé la requête (HTTP 400).` |
| Délai dépassé (`LLM_TIMEOUT_S`, 60 s) | `Le service de génération n'a pas répondu à temps.` |
| Autre | `Le service de génération est indisponible.` |

Le message d'erreur est enregistré en base comme réponse de l'assistant, avec le statut `error`.

## Historique : `GET /api/v1/conversations/{id}`

`ConversationDTO` : `id`, `created_at`, `updated_at`, `messages[]`. Chaque message contient `id`,
`role` (`user` ou `assistant`), `content`, `created_at`, `medicament`, `status` (`ok`, `refused`,
`error` ou `interrupted`, pour l'assistant), `ttft_ms`, `latency_ms`, `total_latency_ms`, `confidence`
et `citations[]` (`CitationDTO`).

## Disponibilité : `GET /api/v1/pharmacies/availability`

Paramètres : `medicament` (obligatoire, mêmes valeurs que pour le chat) et `ville` (facultatif).
Réponse `AvailabilityDTO` :

- `medicament`, `ville` ;
- `pharmacies[]`, chacune avec `pharmacie_id`, `nom`, `ville`, `adresse`, `de_garde`, `quantite`,
  `disponible` et `mis_a_jour`, triées en stock d'abord, puis de garde ;
- `en_stock` et `total_unites`.

## Santé : `GET /health`

Elle répond toujours 200. `status` vaut `ok`, ou `degraded` si Qdrant ou PostgreSQL ne répond pas, ou
si aucun LLM n'est configuré. Les autres champs :

- `qdrant` : `ok`, `collection`, `points` ;
- `postgres` : `ok`, `detail` ;
- `models` : `embedding`, `reranker` (`null` si désactivé), `bm25_chunks`, `llm` (`null` si la clé est
  absente).
