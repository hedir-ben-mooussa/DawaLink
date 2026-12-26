# Déploiement de DawaLink (S7) — Docker Compose « prod »

`docker-compose.prod.yml` lance toute l'application sur un poste : Qdrant, PostgreSQL, le backend
FastAPI et le frontend Next.js. Seuls deux ports sont publiés :

- **3000** : l'interface ;
- **8000** : l'API (`/docs`, `/health`).

Qdrant et PostgreSQL ne sont joignables que sur le réseau interne du compose.

## Prérequis

- Docker Desktop (ou Docker Engine) avec Compose v2. Prévoir :
  - **au moins 4 Go de RAM** pour la VM Docker : le backend en occupe environ 1,8 Go une fois bge-m3
    chargé ;
  - **environ 10 Go de disque** : 2,1 Go d'images et 5,4 Go de cache des modèles.
- Les volumes de données existants, déjà créés par le compose de dev et l'ingestion :

  | Volume | Contenu | Monté sur |
  | --- | --- | --- |
  | `projets_qdrant_data` | Collection `dawalink_notices_1024` (357 points) | `qdrant:/qdrant/storage` |
  | `projets_postgres_data` | Historique (`conversations`, `messages`, `citations`) et stocks (`pharmacie`, `stock`) | `db:/var/lib/postgresql/data` |
  | `dawalink_models` | Cache Hugging Face (bge-m3, bge-reranker-base) | `backend:/models` (`HF_HOME`) |

  Le compose prod les déclare `external: true` : il ne les crée pas et ne les supprime jamais.
  `docker volume ls` doit les lister. Si `dawalink_models` manque, créez-le
  (`docker volume create dawalink_models`) : bge-m3 sera téléchargé au premier démarrage, environ
  2,3 Go.
- Un fichier `.env` à la racine, copié depuis `.env.example`.

## Variables de `.env`

Seuls les noms sont donnés ici : les valeurs ne sont jamais versionnées.

| Variable | Rôle en prod |
| --- | --- |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Base PostgreSQL. Le compose construit `DATABASE_URL` (hôte `db`) à partir de ces variables. Le mot de passe ne doit pas contenir `@`, `:` ni `/`, qui casseraient l'URL |
| `GROQ_API_KEY` | **Obligatoire** : clé de l'API Groq (le LLM) |
| `QDRANT_COLLECTION_NAME` | `dawalink_notices_1024` |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-m3` |
| `LLM_MODEL`, `LLM_REASONING_EFFORT`, `LLM_*` | Facultatifs (défauts : `openai/gpt-oss-120b`, `low`) |

Imposés par `docker-compose.prod.yml`, quelle que soit leur valeur dans `.env` :

- `QDRANT_HOST=qdrant` et `DATABASE_URL=…@db:5432/…` ;
- `LLM_PROVIDER=groq` ;
- `RERANK_ENABLED=false` ;
- `CORS_ORIGINS=["http://localhost:3000"]`.

L'URL de l'API vue par le navigateur (`NEXT_PUBLIC_API_URL=http://localhost:8000`) est figée dans
l'image du frontend au moment du build.

## Commandes

```bash
# 1. Libérer les ports et la base : le compose de dev ne doit pas tourner en même temps
docker compose stop                                   # PAS « down -v »

# 2. Construire et lancer
docker compose -f docker-compose.prod.yml up -d --build

# 3. Vérifier
docker compose -f docker-compose.prod.yml ps          # 4 services « healthy »
curl http://localhost:8000/health                     # status ok, 357 points, reranker null
# Interface : http://localhost:3000   API : http://localhost:8000/docs

# Journaux (chargement des modèles, échauffement, requêtes)
docker compose -f docker-compose.prod.yml logs -f backend

# Arrêter, en gardant conteneurs et données
docker compose -f docker-compose.prod.yml stop

# Mettre à jour après un git pull : reconstruire et relancer
docker compose -f docker-compose.prod.yml up -d --build

# Revenir au compose de dev
docker compose -f docker-compose.prod.yml stop
docker compose start                                  # Qdrant et PostgreSQL de dev, ports 6333 et 5432
```

`docker compose -f docker-compose.prod.yml down` (sans `-v`) supprime les conteneurs et le réseau,
mais garde les volumes. **N'utilisez jamais `down -v` ni `docker volume rm`** : ils supprimeraient la
collection Qdrant, l'historique et les stocks, ou le cache des modèles.

Ordre de démarrage, garanti par `depends_on: condition: service_healthy` :

1. Qdrant et PostgreSQL ;
2. le backend : chargement de bge-m3 et de l'index BM25, puis échauffement ;
3. une fois `/health` à 200, le frontend.

## Mesures (25/12/2026, PC portable, CPU, VM Docker de 8 processeurs et 3,7 Go de RAM)

| Mesure | Valeur |
| --- | --- |
| Image `dawalink-backend` | 1,84 Go (dont torch CPU 797 Mo) |
| Image `dawalink-frontend` | 282 Mo |
| `up -d --build` complet (reconstruction de l'image backend comprise) | 6 min 50 s |
| Démarrage du backend (conteneur lancé → « DawaLink prêt ») | 43 s, dont 8,6 s d'échauffement de bge-m3 |
| Reconstruction du frontend seul | 35 s |

## Dépannage

| Symptôme | Cause et solution |
| --- | --- |
| `Bind for 0.0.0.0:8000 failed: port is already allocated` (ou 3000) | Un autre serveur écoute : uvicorn ou `npm run dev` lancés à la main, ou l'autre compose. `netstat -ano \| findstr :8000`, puis arrêtez-le |
| Le conteneur `db` ou `qdrant` ne démarre pas, le volume est déjà utilisé | Le compose de dev tourne encore : `docker compose stop` |
| `/health` : `"llm": null`, événement `error` « GROQ_API_KEY absente » | `GROQ_API_KEY` vide ou absente de `.env`. Corrigez, puis `docker compose -f docker-compose.prod.yml up -d backend` |
| Événement `error` « …refuse la clé API (HTTP 401) » | Clé Groq invalide ou révoquée |
| Événement `error` « …pas d'abonnement actif (HTTP 402) » | Le backend utilise Mistral. Le compose prod impose `LLM_PROVIDER=groq` ; hors compose, vérifiez `LLM_PROVIDER` dans `.env` (une valeur restée à `mistral` donne cette erreur) |
| Événement `error` « Limite de débit… (HTTP 429) » | Quota gratuit de Groq : 8 000 tokens par minute, soit environ une question par minute ; 100 requêtes par jour par modèle. Attendez une minute, ou le lendemain pour le quota du jour. Le backend réessaie déjà une fois après l'attente demandée par Groq |
| Le backend reste longtemps en `health: starting` | Premier démarrage : téléchargement de bge-m3 (environ 2,3 Go) si `dawalink_models` est vide, puis chargement sur CPU. Le healthcheck tolère 300 s. Suivez avec `logs -f backend` |
| Réponses lentes (TTFT de plusieurs secondes) | Recherche sur CPU dans la VM Docker. Donnez plus de RAM et de processeurs à Docker Desktop (WSL : `memory=8GB` dans `%UserProfile%\.wslconfig`) |
| Le panneau « Disponibilité » affiche une erreur | La base n'a pas les tables `pharmacie` et `stock` : les scripts `db/init` ne s'exécutent que sur un volume vide. Appliquez-les une fois avec `docker exec -i dawalink_prod_db psql -U <utilisateur> -d <base> < db/init/01_schema.sql`, puis `02_seed.sql` |
| L'interface affiche « serveur injoignable » | Le backend n'est pas `healthy`, ou l'image du frontend a été construite avec une autre `NEXT_PUBLIC_API_URL` : reconstruisez-la |

## Limites

- **CPU seulement** : l'embedding de la question (bge-m3) domine la latence. Le TTFT mesuré dans la stack
  prod est de 4,5 à 8,7 s, loin de l'objectif de 800 ms (`docs/fiche_evaluation_ia.md`, § 4). Le
  reranker est désactivé : 65 s par question sur CPU.
- **Offre gratuite de Groq** : environ une question par minute et 100 requêtes par jour par modèle.
  Elle suffit pour une démo, pas pour une officine.
- **Image backend d'environ 1,8 Go** à cause de torch, loin de l'objectif de 350 Mo. La piste à suivre
  est ONNX Runtime ou fastembed (README, « CI & Docker »).
- Déploiement mono-poste, en HTTP, sans authentification : à ne pas exposer sur Internet tel quel. Il
  faudrait un reverse proxy HTTPS, une authentification et `CORS_ORIGINS` limité au domaine.
- Les composes de dev et de prod partagent les mêmes volumes : il ne faut jamais les lancer en même
  temps.
