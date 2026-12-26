# Fiche d'évaluation IA — moteur RAG DawaLink (S3-S4)

> **Mise à jour du 25/12/2026 : passage de Mistral à Groq.** Le compte Mistral répond
> `HTTP 402 — You need a subscription to access this API` (`billing_no_api_budget_configured`) : son
> offre gratuite ne donne pas accès à l'API. Le générateur est donc **Groq** (API compatible OpenAI,
> offre gratuite), avec `openai/gpt-oss-120b`. Le juge Ragas est `openai/gpt-oss-20b` : un autre
> modèle, pour ne pas partager le quota du générateur (chez Groq, les quotas gratuits sont comptés
> par modèle) et pour limiter le biais d'auto-évaluation. Mistral reste disponible
> (`LLM_PROVIDER=mistral`).
>
> Mesures disponibles :
> - retrieval sur 30 questions ;
> - comparaison de 2 rerankers (§ 2 bis) ;
> - Ragas (§ 3) ;
> - TTFT réel par l'API (§ 4).

## 1. Protocole

### Système évalué

| Élément | Réglage |
| --- | --- |
| Corpus | 10 PDF (5 médicaments × RCP + notice), collection Qdrant `dawalink_notices_1024` (1024 / 128 tokens, 357 chunks) |
| Recherche dense | `BAAI/bge-m3` (1024 dimensions, Cosine), top-20, filtre `medicament` |
| Recherche lexicale | BM25 (`rank-bm25`, Okapi) sur titre de rubrique + contenu, construit au démarrage par scroll Qdrant ; minuscules, accents retirés, mots vides français ; même filtre, top-20 |
| Fusion | Reciprocal Rank Fusion, score = Σ 1 / (60 + rang) |
| Reranker | Optionnel (`RERANK_ENABLED`, **désactivé par défaut**). Cross-encoder sur les 20 premiers candidats fusionnés → top-5 ; comparés : `BAAI/bge-reranker-base` et `BAAI/bge-reranker-v2-m3` (512 tokens max par paire) |
| Génération | Groq `openai/gpt-oss-120b`, `reasoning_effort=low`, température 0,1, 1024 tokens max (raisonnement compris). Prompt : « uniquement les extraits, citations [1]…[5], refus explicite ». Raisonnement jamais transmis au frontend |
| Juge Ragas | Groq `openai/gpt-oss-20b` (`reasoning_effort=low`, température 0) via l'endpoint compatible OpenAI, Ragas 0.4.4 ; embeddings bge-m3 |
| Matériel | PC portable, CPU seul (pas de GPU), Python 3.12, torch 2.16 CPU |

### Jeu de test

- `data/golden/golden_dataset.jsonl` : 30 questions de pharmacien (6 par médicament, 20 avec le
  passage principal dans le RCP, 10 dans la notice), avec les rubriques attendues et une réponse de
  référence.
- `data/benchmark_golden.json` (format S3, construit par `scripts/build_golden_json.py`) :
  `id`, `question`, `medicament`, `ground_truth`, `contexts` (texte des 204 chunks des rubriques
  attendues dans `dawalink_notices_1024`).

### Mesures

- **Retrieval** : un résultat est pertinent s'il a le même `doc_id` et le même `rubrique_num`
  qu'une rubrique attendue. Recall@k = part des questions avec au moins un résultat pertinent dans
  le top-k ; MRR = moyenne de 1 / rang du premier pertinent (0 s'il n'est pas dans le top-5).
  Trois modes comparés sur les mêmes questions : dense seul, hybride RRF, hybride + reranker.
- **Ragas** : faithfulness, answer_relevancy, context_precision (avec référence),
  context_recall, sur les 5 extraits envoyés au LLM et la réponse de référence du golden.
- **Latences** : retrieval = embedding de la question + Qdrant + BM25 + fusion ; rerank = cross-encoder
  seul ; TTFT et total comptés depuis le début de la requête (retrieval compris), en streaming.
  Un appel d'échauffement est exclu des mesures.

Commandes :
- `python scripts/evaluate_rag.py --pause 25` : tout, avec reprise automatique ;
- `--retrieval-only` : retrieval seul ;
- `python scripts/compare_rerankers.py` : comparaison des rerankers.

Résultats bruts dans `data/processed/` : `evaluation_rag.json`, `evaluation_rag.jsonl` (une ligne par
question) et `compare_rerankers.json`.

## 2. Résultats du retrieval (30 questions, top-5)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Dense seul (bge-m3) | 86,7 % | 93,3 % | 96,7 % | 0,896 |
| **Hybride RRF (dense + BM25)** | **90,0 %** | **96,7 %** | **96,7 %** | **0,922** |
| Hybride + reranker (bge-reranker-base) | 73,3 % | 93,3 % | 93,3 % | 0,828 |
| Hybride + reranker (bge-reranker-v2-m3) | 90,0 % | **100 %** | **100 %** | **0,950** |

Objectif de la fiche de cadrage : Recall@5 ≥ 80 % → **atteint par tous les modes**.

### Avant / après : ce que change chaque étape

| Id | Question | Attendu | Dense | RRF | Reranker |
| --- | --- | --- | ---: | ---: | ---: |
| q021 | Dans quels cas ne faut-il jamais donner d'oméprazole ? | notice 2, RCP 4.3 | 5 | **1** | **1** (RCP 4.3) |
| q008 | Un patient qui a déjà fait un ulcère de l'estomac peut-il prendre de l'ibuprofène ? | notice 2, RCP 4.3 | 3 | **1** | 1 |
| q014 | Un patient allergique à la pénicilline peut-il prendre de l'amoxicilline ? | notice 2, RCP 4.3 | 3 | 3 | **1** |
| q010 | Que faire en cas d'intoxication à l'ibuprofène ? | notice 3, RCP 4.9 | 1 | 3 | **absent** |
| q020 | Peut-on délivrer de l'oméprazole à un patient sous clopidogrel ? | RCP 4.5 | 1 | 1 | 3 |
| q002, q004, q006, q009, q013 | (posologie rénale, AVK, durée sans ordonnance, lithium, DFG) | — | 1 | 1 | 2 |
| q028 | Que risque un patient qui a avalé une grosse quantité de metformine ? | RCP 4.9 | absent | absent | absent |

Rang de la première rubrique attendue (« absent » = hors du top-5).

- **BM25 corrige deux questions** (q021, q008) que la recherche dense classait 5ᵉ et 3ᵉ : les mots
  exacts (« oméprazole », « ulcère ») font remonter la notice. Exemple POC q021 : dense →
  RCP 4.2, 5.2, 4.8, 4.6 avant la notice 2 au rang 5 ; RRF → notice 2 au rang 1 ; reranker → RCP 4.3
  (contre-indications) au rang 1, puis notice 2.
- **Le reranker corrige une question** (q014, allergie à la pénicilline : 3ᵉ → 1ᵉʳ) et sort RCP 4.3
  en tête pour q021, mais **en dégrade sept** (q002, q004, q006, q009, q010, q013, q020) : il place
  devant une rubrique voisine qui parle du même sujet (5.2 pharmacocinétique pour l'insuffisance
  rénale, 4.4 mises en garde au lieu de 4.5 interactions, notice 0 en-tête…). q010 sort du top-5.
- **q028 reste ratée partout** : la question ne contient ni « surdosage » ni « dose excessive » ;
  les trois modes renvoient 4.4 (acidose lactique), 4.6, 4.8, 4.2. Ni BM25 (aucun mot commun avec
  la rubrique 4.9) ni le reranker ne la récupèrent.

## 2 bis. Comparaison des rerankers (S4)

`scripts/compare_rerankers.py` lance une seule recherche hybride par question. Chaque reranker note
ensuite les mêmes 20 candidats fusionnés et garde le top-5. La latence est celle du cross-encoder seul,
sur CPU, sans le premier appel d'échauffement.

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | Rerank moyen (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybride RRF, sans reranker | 90,0 % | 96,7 % | 96,7 % | 0,922 | 0 |
| + `BAAI/bge-reranker-base` (278 M) | 73,3 % | 93,3 % | 93,3 % | 0,828 | 14,4 s |
| + `BAAI/bge-reranker-v2-m3` (568 M, multilingue) | 90,0 % | **100 %** | **100 %** | **0,950** | **64,6 s** |

Questions dont le rang change par rapport à l'hybride :
- **bge-reranker-base** : 1 améliorée (q014) et 7 dégradées (q002, q004, q006, q009, q010, q013,
  q020). Même constat qu'en S3.
- **bge-reranker-v2-m3** : 3 améliorées et 1 dégradée (q004).
  - q010 (intoxication à l'ibuprofène) revient dans le top-5.
  - q014 passe au rang 1.
  - **q028** (« grosse quantité de metformine »), ratée par tous les autres modes, trouve la rubrique
    4.9 Surdosage.

**Choix : `RERANK_ENABLED=false` par défaut. Si on l'active, le modèle est `bge-reranker-v2-m3`.**

- v2-m3 est le seul reranker qui améliore l'hybride : MRR +0,028, Recall@5 de 96,7 à 100 %. Il
  serait donc le modèle à activer.
- Le gain tient en 2 questions nettes sur 30 (3 améliorées, 1 dégradée), soit 6,7 points de Recall@5,
  à la limite du bruit sur un si petit jeu.
- Il coûte **65 s par question sur ce CPU** (≈ 3 s par paire). Dans l'API, le premier token arrive
  alors après 84 à 143 s (§ 4), ce qui est incompatible avec un assistant au comptoir.
- Sur GPU, ou en ONNX int8 avec 10 candidats au lieu de 20, il deviendrait raisonnable : à réévaluer
  au déploiement (S7).
- Pour l'activer : `RERANK_ENABLED=true`. `RERANKER_MODEL_NAME` vaut par défaut
  `BAAI/bge-reranker-v2-m3`, mais un `.env` existant peut encore fixer `bge-reranker-base`.
- Sans reranker, `done.confidence` et `citation.rerank_score` sont absents du flux SSE. Le frontend
  le gère déjà (`docs/contrat_api_frontend.md`).

## 3. Génération et Ragas (8 questions sur 30)

Réglages :
- générateur : Groq `openai/gpt-oss-120b` ; juge : `openai/gpt-oss-20b` ;
- hybride RRF top-5, sans reranker (réglage par défaut) ;
- contexts = les 5 extraits envoyés au LLM ; référence = réponse du golden.

| Métrique Ragas | Objectif | Moyenne | Médiane | Min | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faithfulness | ≥ 0,85 | **0,823** (non atteint) | 0,917 | 0,50 | 8 |
| Answer relevancy | ≥ 0,80 | **0,724** (non atteint) | 0,691 | 0,57 | 8 |
| Context precision | — | **0,875** | 0,917 | 0,58 | 8 |
| Context recall | ≥ 0,80 | **1,000** (atteint) | 1,000 | 1,00 | 8 |

| Id | Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | ---: | ---: | ---: | ---: |
| q001 | 1,00 | 0,87 | 0,83 | 1,00 |
| q002 | 0,50 | 0,64 | 0,83 | 1,00 |
| q003 | 0,83 | 0,70 | 1,00 | 1,00 |
| q004 | 1,00 | 0,69 | 0,75 | 1,00 |
| q005 | 1,00 | 0,88 | 1,00 | 1,00 |
| q006 | 1,00 | 0,57 | 0,58 | 1,00 |
| q007 | 0,50 | 0,68 | 1,00 | 1,00 |
| q008 | 0,75 | 0,77 | 1,00 | 1,00 |

**Couverture : 8 questions sur 30 (q001 à q008, surtout du paracétamol et de l'ibuprofène).** Les
22 questions restantes (q009 à q030) attendent le quota du lendemain. Le quota gratuit du juge
`gpt-oss-20b` (100 requêtes par jour) a été épuisé à q009 : environ 11 appels du juge par question,
plus les relances sur la limite par minute. Pour reprendre :
`python scripts/evaluate_rag.py --pause 25`. Les questions déjà notées sont lues dans
`evaluation_rag.jsonl` et ne sont pas refaites. Il faut environ 3 jours de quota pour finir, ou un juge
de secours (`--judge-model qwen/qwen3.8-27b`, qui a son propre quota), au prix d'un juge différent
selon les questions.

Lecture :
- **Context recall 1,0** : pour ces 8 questions, les 5 extraits contiennent tout ce que la référence
  affirme. C'est cohérent avec le Recall@5 de 96,7 %.
- **La faithfulness est pénalisée par la phrase de prudence imposée par le prompt.** Les réponses à
  0,5 (q002, q007) sont justes et citées : 3 g par jour pour une clairance de 20 mL/min, 3 comprimés de
  400 mg. Mais elles ne contiennent que deux affirmations, et la seconde est « Vérifiez toujours cette
  information auprès d'un professionnel de santé. », que le juge ne trouve pas dans les extraits.
  **Aucune affirmation médicale inventée n'a été relevée sur ces 8 réponses.** Il faudrait retirer cette
  phrase de la réponse avant Ragas, et recommencer les 30 questions (`--no-resume`) pour ne pas
  mélanger deux protocoles.
- **Answer relevancy 0,72** : la métrique fait générer des questions à partir de la réponse par le juge,
  puis les compare à la vraie question avec bge-m3. Le gras Markdown, la phrase de prudence et les
  réponses très courtes (« 3 000 mg ») font baisser la similarité, sans que la réponse soit hors sujet.
- **Context precision 0,875** : les extraits utiles sont en général en tête. q006 (0,58) est la plus
  faible : l'en-tête de la notice et la rubrique 2 s'intercalent avant la rubrique 3.

Les métriques Ragas dépendent du juge. Avec un juge plus petit que le générateur (20b contre 120b), les
scores sont indicatifs ; on ne peut pas les comparer à une évaluation faite avec un autre juge.

## 4. Latences

### Recherche (CPU, 30 questions, après échauffement, mesures du 25/12/2026)

| Étape | Moyenne | Médiane | P95 | Objectif |
| --- | ---: | ---: | ---: | ---: |
| Retrieval total (sans reranker) | 532 ms | 510 ms | 971 ms | < 200 ms : **non atteint** |
| dont embedding bge-m3 de la question | 487 ms | 460 ms | 861 ms | |
| dont recherche Qdrant (HNSW + filtre) | 42 ms | 36 ms | 102 ms | |
| dont BM25 (357 chunks, en mémoire) | 2 ms | 1 ms | 7 ms | |
| Rerank bge-reranker-base (20 paires) | 14,4 s | | | < 150 ms : **non atteint** |
| Rerank bge-reranker-v2-m3 (20 paires) | 64,6 s | | | < 150 ms : **non atteint** |

Ces mesures sont deux fois plus rapides qu'en S3 (retrieval 1 053 ms, bge-reranker-base 21,9 s) : le
poste était alors bridé.

### TTFT réel par l'API (démo S4)

Protocole :
- `uvicorn backend.app.main:app` avec Qdrant et PostgreSQL du compose, Groq `openai/gpt-oss-120b`
  (`reasoning_effort=low`) ;
- 5 questions du golden, une par médicament (q001, q007, q013, q019, q025), envoyées à
  `POST /api/v1/chat/stream` avec un filtre `medicament` ;
- les temps sont mesurés côté client, depuis l'envoi de la requête ;
- les 10 échanges sont enregistrés en base (statut `ok`, 50 citations).

| Mesure (5 questions) | Sans reranker | Avec bge-reranker-v2-m3 | Objectif |
| --- | ---: | ---: | ---: |
| **TTFT** (premier événement `token`), médiane | **3,1 s** | 104,8 s | < 800 ms |
| TTFT, min – max | 1,2 – 14,7 s | 84,3 – 143,1 s | |
| Arrivée des sources (fin de la recherche), médiane | 2,7 s | 104,0 s | |
| **Part du LLM** (sources → premier token), médiane | **0,50 s** | 0,87 s | |
| Part du LLM, min – max | 0,44 – 1,40 s | 0,61 – 2,14 s | |
| Total de bout en bout, médiane | 3,4 s | 105,2 s | P95 < 3,5 s |
| Tokens de raisonnement reçus par le client | 0 | 0 | 0 |

Détail sans reranker :

| Question | Sources | 1er token | Total |
| --- | ---: | ---: | ---: |
| q001 | 3 657 ms | 4 550 ms | 4 810 ms |
| q007 | 13 350 ms | 14 748 ms | 16 189 ms |
| q013 | 2 684 ms | 3 119 ms | 3 399 ms |
| q019 | 884 ms | 1 365 ms | 1 875 ms |
| q025 | 667 ms | 1 171 ms | 1 325 ms |

**Objectif TTFT < 800 ms : non atteint sur ce poste. La part de Groq est dans l'objectif (médiane
0,50 s) ; c'est la recherche sur CPU qui ne l'est pas.**

- **Groq est rapide.** Le premier token arrive 0,44 à 1,4 s après les sources, raisonnement « low »
  compris, pour un prompt d'environ 6 000 tokens.
- **La recherche sur CPU domine et varie beaucoup.** Les deux premières questions après le démarrage
  ont attendu 3,5 et 12,9 s : bge-m3 est encore froid et le PC sort de la comparaison des rerankers.
  Une fois chaud, la recherche prend 0,5 à 0,7 s, et le TTFT tombe à 1,0 à 1,2 s.
- **Pour passer sous 800 ms** :
  - embedding de la question sur GPU ou en ONNX int8 (≈ 50 ms) ;
  - échauffement de bge-m3 au démarrage du lifespan ;
  - éventuellement `openai/gpt-oss-20b` comme générateur. Son TTFT sur un prompt court est de 0,5 s,
    contre 1,3 s pour le 120b, mais sa qualité reste à vérifier avec Ragas.
- **Avec le reranker v2-m3, le TTFT dépasse 80 s** : c'est la raison du choix `RERANK_ENABLED=false`
  (§ 2 bis).

### De bout en bout sur la stack prod (S7)

Protocole :
- `docker-compose.prod.yml` : Qdrant, PostgreSQL, backend et frontend en conteneurs, VM Docker de
  8 processeurs et 3,7 Go de RAM ;
- **échauffement de bge-m3 au démarrage** (8,6 s, payées avant que le service ne soit « prêt ») ;
- Groq `gpt-oss-120b`, sans reranker ;
- mêmes questions que la démo S4 (q001, q007, q025), 60 s de pause entre elles ;
- temps mesurés côté client.

| Question | Sources | **TTFT** | Total | Ordre SSE | Citations ⊆ sources | Raisonnement | Base |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| q001 (paracétamol) | 6,6 s | **7,6 s** | 7,8 s | ✓ | [1] ⊆ [1-5] ✓ | aucun | user + assistant `ok`, 5 citations ✓ |
| q007 (ibuprofène) | 4,3 s | **5,1 s** | 5,2 s | ✓ | [1, 2] ✓ | aucun | ✓ |
| q025 (metformine) | 3,8 s | **4,6 s** | 4,7 s | ✓ | [1] ✓ | aucun | ✓ |
| Capture d'écran, ibuprofène et grossesse (deux passages) | 3,8 / 7,6 s | 4,7 / 8,7 s | 5,0 / 9,0 s | ✓ | ✓ | aucun | ✓ |

Autres vérifications :
- disponibilité en pharmacie : 200 pour les 5 médicaments ;
- question vide : 422 ;
- médicament inconnu : 422, sur le chat comme sur les stocks ;
- `/health` : `ok`, 357 points, `llm` `openai/gpt-oss-120b`, `reranker` `null`.

**TTFT avant et après l'échauffement** (même question, première après le démarrage) :

| | Avant (S4, uvicorn sur l'hôte, sans échauffement) | Après (S7, stack prod, avec échauffement) |
| --- | ---: | ---: |
| q001, 1re question après le démarrage | 4,55 s (recherche 3,5 s) | 7,6 s (recherche 6,2 s) |
| q007, 2e question | **14,7 s** (recherche 12,9 s) | **5,1 s** (recherche 4,1 s) |
| q025 | 1,2 s (recherche 0,5 s) | 4,6 s (recherche 3,6 s) |

- **L'échauffement fait son travail.** Les 8,6 s du premier passage de bge-m3 sont maintenant payées au
  démarrage. Les grosses pointes de la démo S4 (12,9 s de recherche sur q007) disparaissent : les trois
  questions suivent la même tendance.
- **Le conteneur est plus lent que l'hôte**, de 3,6 à 6,2 s de recherche contre 0,5 à 0,7 s une fois
  chaud. La VM Docker n'a que 3,7 Go de RAM, dont 1,75 Go pris par le backend, et torch y utilise
  4 threads. La comparaison ne mesure donc pas que l'échauffement : l'environnement change aussi. Donner
  plus de mémoire à Docker (`.wslconfig`) est la première chose à essayer.
- La part de Groq (sources → premier token) reste de 0,7 à 1 s. **L'objectif de 800 ms n'est pas
  atteint en prod sur ce poste.**

## 5. Analyse

1. **Le retrieval hybride RRF reste le réglage servi par défaut** : Recall@1 90 %, Recall@5 96,7 %,
   MRR 0,922. Il gagne 3,3 points de Recall@1 sur le dense seul, pour environ 2 ms de BM25.
2. **bge-reranker-base dégrade** (MRR −0,094 ; 7 questions dégradées sur 8 changées) et coûte 14 s sur
   CPU. **bge-reranker-v2-m3 améliore** (MRR +0,028, Recall@5 100 %, q028 retrouvée) mais coûte 65 s.
   Les deux sont désactivés par défaut. v2-m3 sera à réactiver au déploiement sur GPU ou en ONNX int8
   (§ 2 bis).
3. **La génération par Groq est fidèle aux extraits.** Aucune invention relevée sur 8 réponses. Le
   refus et les citations [n] sont respectés. Les scores sous l'objectif (faithfulness 0,82, answer
   relevancy 0,72) viennent surtout de la phrase de prudence et de réponses très courtes (§ 3).
4. **TTFT** : la part de Groq (0,5 s en médiane) tient l'objectif de 800 ms ; la recherche sur CPU,
   non. C'est l'embedding de la question par bge-m3 qu'il faut accélérer (§ 4).
5. **q028 (surdosage)** : seul bge-reranker-v2-m3 la récupère. Sans reranker, il faudrait une
   réécriture de la question par le LLM (« grosse quantité » → « surdosage ») ou des synonymes métier
   dans BM25.

## 6. Limites

- 30 questions seulement : une question vaut 3,3 points de Recall. Les écarts dense / RRF / v2-m3 (1 à
  2 questions nettes) sont dans le bruit ; la dégradation par bge-reranker-base (7 questions) ne l'est
  pas.
- **Ragas sur 8 questions seulement** (quota gratuit du juge), et surtout du paracétamol et de
  l'ibuprofène. Les moyennes ne sont pas représentatives des 5 médicaments.
- Golden en brouillon (`data/golden/LISEZ-MOI.md`), écrit par l'équipe, sans validation par un
  pharmacien.
- Pertinence au niveau de la rubrique, pas du passage : une réponse correcte trouvée dans une autre
  rubrique compte comme ratée.
- Le juge (gpt-oss-20b) est plus petit que le générateur ; ses jugements en français médical ne sont pas
  validés par un humain.
- TTFT mesuré sur 5 questions par configuration, sur un seul poste CPU, partagé avec d'autres calculs.
  Il n'est pas représentatif du déploiement (S7).
- Offre gratuite de Groq : 100 requêtes par jour et 8 000 tokens par minute, pour chaque modèle. Elle
  convient à une démo et à des tests manuels, pas à un usage réel en officine.
