# Fiche d'évaluation IA — moteur RAG DawaLink (S3)

> **Statut (25/12/2026) : évaluation partielle.** Le retrieval (dense, hybride RRF, reranker) et ses
> latences sont mesurés sur les 30 questions. **La génération et les métriques Ragas n'ont pas pu être
> mesurées** : l'API Mistral répond `HTTP 402 — You need a subscription to access this API`
> (`billing_no_api_budget_configured`). La clé est lue, mais le compte Mistral n'a pas de plan ou de
> budget API actif. Les sections concernées sont marquées « à mesurer » ; le protocole et le code sont
> prêts (`scripts/evaluate_rag.py`).

## 1. Protocole

### Système évalué

| Élément | Réglage |
| --- | --- |
| Corpus | 10 PDF (5 médicaments × RCP + notice), collection Qdrant `dawalink_notices_1024` (1024 / 128 tokens, 357 chunks) |
| Recherche dense | `BAAI/bge-m3` (1024 dimensions, Cosine), top-20, filtre `medicament` |
| Recherche lexicale | BM25 (`rank-bm25`, Okapi) sur titre de rubrique + contenu, construit au démarrage par scroll Qdrant ; minuscules, accents retirés, mots vides français ; même filtre, top-20 |
| Fusion | Reciprocal Rank Fusion, score = Σ 1 / (60 + rang) |
| Reranker | Cross-encoder `BAAI/bge-reranker-base` (512 tokens max par paire) sur les 20 premiers candidats fusionnés → top-5 |
| Génération | `mistral-small-latest`, température 0,1, prompt « uniquement les extraits, citations [1]…[5], refus explicite » |
| Juge Ragas | `mistral-small-latest` via l'endpoint compatible OpenAI (`https://api.mistral.ai/v1`), Ragas 0.4.4 ; embeddings bge-m3 |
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
- **Ragas** (à mesurer) : faithfulness, answer_relevancy, context_precision (avec référence),
  context_recall, sur les 5 extraits envoyés au LLM et la réponse de référence du golden.
- **Latences** : retrieval = embedding de la question + Qdrant + BM25 + fusion ; rerank = cross-encoder
  seul ; TTFT et total comptés depuis le début de la requête (retrieval compris), en streaming.
  Un appel d'échauffement est exclu des mesures.

Commande : `python scripts/evaluate_rag.py` (tout) ou `--retrieval-only` ; résultats bruts dans
`data/processed/evaluation_rag.json`.

## 2. Résultats du retrieval (30 questions, top-5)

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Dense seul (bge-m3) | 86,7 % | 93,3 % | 96,7 % | 0,896 |
| **Hybride RRF (dense + BM25)** | **90,0 %** | **96,7 %** | **96,7 %** | **0,922** |
| Hybride + reranker (bge-reranker-base) | 73,3 % | 93,3 % | 93,3 % | 0,828 |

Objectif de la fiche de cadrage : Recall@5 ≥ 80 % → **atteint par les trois modes**.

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

## 3. Génération et Ragas — à mesurer

| Métrique Ragas | Objectif | Résultat |
| --- | ---: | ---: |
| Faithfulness | ≥ 0,85 | à mesurer (API Mistral 402) |
| Answer relevancy | ≥ 0,80 | à mesurer |
| Context precision | — | à mesurer |
| Context recall | ≥ 0,80 | à mesurer |

Dès que le compte Mistral a un plan API actif (le plan gratuit « Experiment » suffit pour ces volumes,
avec des pauses) : `python scripts/evaluate_rag.py --pause 2` (30 questions, ~9 appels du juge par
question) ou `--limit 15` pour un premier passage. Les erreurs 429 sont relancées avec des pauses de
5, 10, 20, 40, 80 s ; une question qui échoue encore est notée en erreur sans arrêter l'évaluation.

## 4. Latences (CPU, 30 questions, après échauffement)

| Étape | Moyenne | Médiane | P95 | Objectif |
| --- | ---: | ---: | ---: | ---: |
| Retrieval total | 1 053 ms | 722 ms | 3 476 ms | < 200 ms : **non atteint** |
| dont embedding bge-m3 de la question | 927 ms | 590 ms | 3 229 ms | |
| dont recherche Qdrant (HNSW + filtre) | 116 ms | 83 ms | 284 ms | |
| dont BM25 (357 chunks, en mémoire) | 10 ms | 7 ms | 30 ms | |
| Rerank (20 paires, bge-reranker-base) | 21 943 ms | 22 277 ms | 32 335 ms | < 150 ms : **non atteint** |
| TTFT (streaming) | à mesurer | | | < 800 ms |
| Total de bout en bout | à mesurer | | | P95 < 3,5 s |

Pourquoi ces objectifs ne sont pas atteints sur ce poste :

- **Tout tourne sur CPU.** L'embedding d'une question par bge-m3 (568 M paramètres) coûte ~0,6 à 1 s ;
  la recherche elle-même (Qdrant + BM25) reste sous 130 ms en moyenne, donc dans l'objectif.
- **Le reranker est le goulot** : 20 paires × 512 tokens dans un XLM-RoBERTa base (278 M paramètres),
  soit ~1,1 s par paire. Sur GPU, le même calcul prend quelques dizaines de ms.
- **Le poste est lent et instable** : en S2, l'ingestion a pris 4 à 12 fois plus de temps qu'à
  l'étape précédente sur la même machine (veille / bridage). Les latences ci-dessus sont donc une
  borne haute ; la variance (P95 ≈ 3 à 5 × la médiane) le confirme.

## 5. Analyse

1. **Le retrieval hybride RRF est le meilleur réglage mesuré** : Recall@1 90 %, MRR 0,922,
   +3,3 points de Recall@1 sur le dense seul, pour ~10 ms de plus. Il confirme le choix de la fiche de
   cadrage (dense + BM25).
2. **bge-reranker-base n'apporte rien ici, il dégrade** (MRR −0,094) et coûte ~22 s sur CPU.
   Causes probables :
   - modèle entraîné surtout sur l'anglais et le chinois, moins bon en français médical que
     bge-m3 ;
   - chunks de 1024 tokens tronqués à 512 : la fin du chunk, souvent la partie utile, n'est pas lue ;
   - critère strict : le reranker choisit souvent une rubrique voisine qui contient aussi la réponse
     (q020 : la notice 2 mentionne le clopidogrel), comptée comme ratée.
3. **Recommandation pour la suite** : désactiver bge-reranker-base par défaut tant qu'il n'est pas
   battu (servir l'hybride RRF top-5), et tester en S3/S4 `BAAI/bge-reranker-v2-m3` (multilingue,
   8 192 tokens) sur GPU ou en ONNX quantifié int8, avec 10 candidats au lieu de 20.
4. **q028 (surdosage) demande autre chose qu'un meilleur classement** : réécriture de la question
   par le LLM (« grosse quantité » → « surdosage »), expansion de requête ou synonymes métier dans BM25.

## 6. Limites

- 30 questions seulement : une question vaut 3,3 points de Recall. Les écarts dense / RRF (une
  question au rang 1) sont dans le bruit ; la dégradation par le reranker (7 questions) ne l'est pas.
- Golden en brouillon (`data/golden/LISEZ-MOI.md`), écrit par l'équipe, sans validation par un
  pharmacien.
- Pertinence au niveau de la rubrique, pas du passage : une réponse correcte trouvée dans une autre
  rubrique compte comme ratée.
- Ragas, TTFT et latence de bout en bout non mesurés (API Mistral) ; le juge Ragas sera le même
  modèle que le générateur (biais d'auto-évaluation possible).
- Latences mesurées sur un seul poste CPU, non représentatif du déploiement (S7).
