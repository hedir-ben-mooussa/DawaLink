# Stratégie de découpage (chunking)

## Choix : découpage par rubriques + récursif

- Un RCP est structuré en rubriques numérotées (4.2 Posologie, 4.6 Grossesse...).
  Une question de pharmacien correspond presque toujours à une rubrique :
  on coupe d'abord aux titres, puis chaque rubrique en morceaux.
- Taille : 1024 tokens, chevauchement 128 tokens, retenus après le benchmark 256 / 512 / 1024
  (voir « Choix final » et benchmark_chunking.md). Les mesures ci-dessous sont faites en 512 / 64.
- Les tableaux de posologie restent entiers en Markdown ; un tableau trop long est coupé
  par lignes en répétant l'en-tête.

## Payload de chaque chunk

doc_id, source, medicament, category (rcp/notice), rubrique, rubrique_num, page,
is_table, content, chunk_id, chunk_index, ingested_at

## Résultats sur notre corpus

Mesures faites avec le tokenizer `BAAI/bge-m3` (512 / 64), Python 3.12, pymupdf 2.2.
« Texte gardé » = part des mots du texte brut du PDF (`page.get_text()`) qu'on retrouve
dans les chunks (comptée en multiensemble, pour que le chevauchement ne gonfle pas le score).

| PDF | Pages | Texte gardé avant | Chunks avant | Texte gardé après | Chunks après | Tableaux | Taille min / moy / max (tokens) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| amoxicilline_notice.pdf | 13 | 32,8 % | 12 | 100,0 % | 23 | 0 | 27 / 267 / 512 |
| amoxicilline_rcp.pdf | 21 | 63,1 % | 26 | 99,9 % | 60 | 7 | 9 / 152 / 505 |
| ibuprofene_notice.pdf | 21 | 28,7 % | 17 | 100,0 % | 57 | 0 | 9 / 187 / 512 |
| ibuprofene_rcp.pdf | 21 | 28,7 % | 17 | 100,0 % | 57 | 0 | 9 / 187 / 512 |
| metformine_notice.pdf | 11 | 13,7 % | 5 | 100,0 % | 20 | 0 | 63 / 301 / 510 |
| metformine_rcp.pdf | 16 | 29,6 % | 17 | 100,0 % | 51 | 1 | 9 / 161 / 510 |
| omeprazole_notice.pdf | 15 | 12,2 % | 6 | 100,0 % | 30 | 0 | 26 / 261 / 508 |
| omeprazole_rcp.pdf | 23 | 27,3 % | 21 | 100,0 % | 74 | 10 | 7 / 185 / 509 |
| paracetamol_notice.pdf | 11 | 35,8 % | 6 | 100,0 % | 21 | 1 | 61 / 240 / 496 |
| paracetamol_rcp.pdf | 12 | 43,5 % | 17 | 99,8 % | 46 | 3 | 8 / 115 / 496 |
| **Total** | **164** | | **144** | | **439** | **22** | |

« Avant » = code de l'étape 6 avec pymupdf 1.28.2. « Après » = correctifs ci-dessous.
Avec pymupdf 1.28.2 et les correctifs, le résultat est le même : 99,8 à 100 % du texte
gardé, mêmes rubriques, 426 chunks (l'oméprazole RCP a moins de tableaux détectés).

- Nombre de PDF : 10
- Nombre de chunks : 439 (dont 22 tableaux)
- Aucun chunk ne dépasse 512 tokens.
- Rubriques reconnues :
  - les 5 RCP : toutes les rubriques, de 1 à 12, avec 4.1 à 4.9, 5.1 à 5.3 et 6.1 à 6.6 ;
  - les 4 notices : 1 à 6 (le sommaire du début reste dans « 0 En-tête du document »).
- Faux titres : aucun (adresses, sommaire des notices et liste numérotée de la notice
  amoxicilline ne créent plus de rubrique).

### Anomalies restantes

- ~~ibuprofene_notice.pdf est une copie du RCP~~ : **résolu**, la vraie notice a remplacé la copie
  (26 chunks en 512 / 64, rubriques 1 à 6) ; la ligne ibuprofene_notice du tableau ci-dessus date
  d'avant ce remplacement.
- Titres de notice coupés sans mot de liaison final (« 1. QU’EST-CE QUE OMEPRAZOLE CRISTERS
  LAB 20 mg, gélule ») : le nom de la rubrique reste tronqué, sans effet sur le découpage.

## Correctifs appliqués

Avant correctif, 90 pages sur 164 disparaissaient et seuls 12 à 63 % du texte de chaque PDF
arrivaient dans les chunks.

1. **Cadres de page ignorés** (`pdf_loader.is_layout_frame`). Avec pymupdf 1.28.2,
   `find_tables()` prenait le cadre des pages imprimées depuis la BDPM pour un tableau
   (139 pages sur 164). Un « tableau » est désormais ignoré s'il a moins de 2 lignes ou
   une seule colonne remplie, ou s'il couvre plus de 60 % de la page et contient un autre
   tableau. Son texte repasse par les blocs de texte, donc par la détection des titres.
   Un grand tableau réel (posologie de l'amoxicilline : 16 lignes × 2 colonnes, 72 % de
   la page) reste un tableau.
2. **Aucun texte perdu** (`chunking.split_table`, `chunk_document`). `split_table` ne
   renvoie plus jamais une liste vide (un tableau sans ligne de données est gardé entier),
   et un morceau de tableau qui dépasse encore 512 tokens est redécoupé par le découpeur
   récursif (`is_table` reste vrai).
3. **Moins de faux titres** (`chunking._accept_heading`). Un titre doit :
   avoir un point après le numéro ou un numéro à point (rejette « 21 AGION ANARGYRON ST. »,
   « 56 ROUTE DE CHOISY ») ; avoir un numéro plus grand que la rubrique en cours (rejette
   la liste « 1. Il est très important… » après la rubrique 6) ; s'il est de premier niveau,
   commencer par un mot en MAJUSCULES (rejette le sommaire « 1. Qu'est-ce que… » des
   notices, garde « 1. QU’EST-CE QUE… »).
4. **Titres sur deux lignes** (`chunking._heading_title`). Si un titre finit par un mot de
   liaison (DE, DES, ET…) et que la ligne suivante, courte, commence en majuscules, elle est
   recollée : « 12 INSTRUCTIONS POUR LA PREPARATION DES RADIOPHARMACEUTIQUES ».
5. **Environnement** : `.venv` recréé en Python 3.12 (`datetime.UTC` de `ingest.py`
   demande Python 3.11 ou plus).

Chaque correctif a ses tests dans `tests/test_pdf_loader.py` et `tests/test_chunking.py`,
avec de vraies lignes tirées des PDF (adresses, sommaire, liste amoxicilline).

## Ingestion

Ingestion complète du corpus (10 PDF de `data/raw/`, dont la vraie notice de l'ibuprofène) dans
Qdrant (v1.12.4, `docker compose up -d qdrant`) avec `scripts/ingest.py --recreate`, une collection
après l'autre, chacune précédée d'un `--dry-run`. Embeddings `BAAI/bge-m3` sur CPU (dimension 1024,
distance Cosine), Python 3.12.10, torch 2.16 (CPU), sentence-transformers 6.3.

| Collection | Réglage (chunk-size / overlap) | Points (= dry-run) | Durée |
| --- | --- | ---: | ---: |
| dawalink_notices | 512 / 64 | 408 | 2 538 s (42 min 18 s) |
| dawalink_notices_256 | 256 / 32 | 550 | 8 483 s (2 h 21 min) |
| dawalink_notices_1024 | 1024 / 128 | 357 | 3 889 s (1 h 4 min 49 s) |

Chunks par PDF :

| PDF | 512 / 64 | 256 / 32 | 1024 / 128 |
| --- | ---: | ---: | ---: |
| amoxicilline_notice.pdf | 23 | 34 | 19 |
| amoxicilline_rcp.pdf | 60 | 73 | 56 |
| ibuprofene_notice.pdf | 26 | 45 | 20 |
| ibuprofene_rcp.pdf | 57 | 77 | 48 |
| metformine_notice.pdf | 20 | 31 | 16 |
| metformine_rcp.pdf | 51 | 62 | 47 |
| omeprazole_notice.pdf | 30 | 43 | 21 |
| omeprazole_rcp.pdf | 74 | 99 | 66 |
| paracetamol_notice.pdf | 21 | 31 | 19 |
| paracetamol_rcp.pdf | 46 | 55 | 45 |
| **Total** | **408** | **550** | **357** |

- Aucun PDF en erreur. Pour chaque collection, le nombre de points est égal au total du dry-run ;
  les 10 `doc_id` sont présents, chaque point a le payload complet (12 champs, voir plus haut) avec
  `doc_id` en minuscules, et les index `medicament`, `category`, `rubrique_num`, `doc_id` existent.
- Les durées ne sont pas comparables entre elles : celle de 512/64 inclut le premier téléchargement
  de bge-m3 (2,6 Go), et le PC s'est mis en veille ou a été bridé pendant les deux suivantes. À
  l'étape précédente (9 PDF, même machine), il fallait 7 à 12 min par collection.
- Contrôle de recherche (512/64, filtre `medicament = ibuprofene`) : « L'ibuprofène est-il autorisé
  pendant la grossesse ? » renvoie la rubrique 4.6 du RCP en premier (score 0,688), puis 4.4 du RCP,
  et la rubrique 2 de la notice aux rangs 4 et 5.

## Choix final

Benchmark `scripts/benchmark_chunking.py` sur le Golden Dataset (`data/golden/golden_dataset.jsonl`,
30 questions, 6 par médicament), top-5 avec filtre `medicament` ; détail dans `benchmark_chunking.md`.

| Collection | Réglage | Points | Recall@1 | Recall@3 | Recall@5 | MRR | Recherche |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dawalink_notices | 512 / 64 | 408 | 83,3 % | 90,0 % | 93,3 % | 0,869 | 24,4 ms |
| dawalink_notices_256 | 256 / 32 | 550 | 86,7 % | 90,0 % | 90,0 % | 0,883 | 17,5 ms |
| dawalink_notices_1024 | 1024 / 128 | 357 | 86,7 % | 93,3 % | **96,7 %** | **0,896** | 24,6 ms |

Les trois réglages atteignent l'objectif de la fiche de cadrage (Recall@5 ≥ 80 %).

**Réglage retenu : 1024 / 128 (`dawalink_notices_1024`).** C'est le meilleur sur les deux critères :
Recall@5 de 96,7 % (29 questions sur 30) et MRR de 0,896. Les rubriques d'un RCP (contre-indications,
surdosage…) tiennent souvent dans un seul chunk de 1024 tokens, ce qui évite qu'une rubrique soit
diluée en plusieurs petits morceaux concurrencés par des rubriques voisines.

Questions ratées (aucune rubrique attendue dans le top-5) :

| Id | Question | Attendu | Ratée par |
| --- | --- | --- | --- |
| q008 | Un patient qui a déjà fait un ulcère de l'estomac peut-il prendre de l'ibuprofène ? | ibuprofene_notice 2, ibuprofene_rcp 4.3 | 256 |
| q021 | Dans quels cas ne faut-il jamais donner d'oméprazole ? | omeprazole_notice 2, omeprazole_rcp 4.3 | 256, 512 |
| q028 | Que risque un patient qui a avalé une grosse quantité de metformine ? | metformine_rcp 4.9 | 256, 512, 1024 |

- q028 est ratée partout : la question ne contient ni « surdosage » ni « dose excessive », et la
  recherche renvoie 4.4 (mises en garde, acidose lactique), 4.6 et 4.8, qui parlent du même risque.
  Un mot-clé exact (BM25) ou un reranker devrait la récupérer.
- q021 : « ne jamais donner » ne ressemble pas à « contre-indications » ; seule la version 1024 met
  4.3 dans le top-5.

Limites et suite :

- 30 questions seulement : une question vaut 3,3 points de Recall. L'écart entre 512 et 1024 tient
  à une question (q021) ; à revalider quand le Golden Dataset grandira.
- Des chunks de 1024 tokens envoient jusqu'à ~5 000 tokens de contexte au LLM pour un top-5 ;
  à surveiller (coût, latence) en S3. Si c'est trop, 512 / 64 reste au-dessus de l'objectif (93,3 %).
- Pistes S3 pour q028 et la précision au rang 1 : recherche hybride (bge-m3 dense + BM25 ou sparse),
  puis reranker (par ex. `BAAI/bge-reranker-v2-m3`) sur un top-20.
- La configuration (`.env`, `scripts/config.py`) pointe encore sur `dawalink_notices` (512 / 64) :
  à basculer sur `dawalink_notices_1024` (1024 / 128) lors du branchement du backend.
