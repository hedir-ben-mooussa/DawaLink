# Stratégie de découpage (chunking)

## Choix : découpage par rubriques + récursif

- Un RCP est structuré en rubriques numérotées (4.2 Posologie, 4.6 Grossesse...).
  Une question de pharmacien correspond presque toujours à une rubrique :
  on coupe d'abord aux titres, puis chaque rubrique en morceaux.
- Taille : 512 tokens, chevauchement 64 tokens (benchmark 512 vs 256 : voir benchmark_chunking.md).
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

- **ibuprofene_notice.pdf est une copie du RCP** : même texte que ibuprofene_rcp.pdf
  (d'où les rubriques 4.1 à 12 d'un RCP). À remplacer par la vraie notice (Nour).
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

Ingestion complète dans Qdrant (v1.12.4, `docker compose up -d qdrant`) avec `scripts/ingest.py --recreate`,
une collection après l'autre. Embeddings `BAAI/bge-m3` sur CPU (dimension 1024, distance Cosine),
Python 3.12.

| Collection | Réglage (chunk-size / overlap) | Points | Durée |
| --- | --- | ---: | ---: |
| dawalink_notices | 512 / 64 | 382 | 581 s (9 min 41 s) |
| dawalink_notices_256 | 256 / 32 | 505 | 408 s (6 min 48 s) |
| dawalink_notices_1024 | 1024 / 128 | 337 | 689 s (11 min 29 s) |

- Corpus : 9 PDF sur 10. **ibuprofene_notice.pdf est exclue** tant que la vraie notice n'a pas
  remplacé la copie du RCP (voir « Anomalies restantes »). Les 9 autres PDF ont été copiés dans un
  dossier temporaire hors du dépôt et passés avec `--raw-dir`.
- Pour chaque collection, le nombre de points est égal au total du dry-run. Chaque point a le payload
  complet, et `doc_id`, `medicament` et `category` sont en minuscules, y compris pour les fichiers
  nommés en majuscules (`AMOXICILLINE_Notice.pdf` → `amoxicilline_notice`).
- Idempotence : relancer `--pdf paracetamol_rcp.pdf` sans `--recreate` sur `dawalink_notices`
  laisse le total à 382 points (46 pour ce document).
- Contrôle de recherche (512/64, filtre `medicament = ibuprofene`) : « L'ibuprofène est-il autorisé
  pendant la grossesse ? » renvoie la rubrique 4.6 du RCP en premier (score 0,688).

Quand la vraie notice de l'ibuprofène sera dans `data/raw/`, l'ajouter à chaque collection
(sans `--recreate`) :

```bash
python scripts/ingest.py --collection <nom> --chunk-size <N> --chunk-overlap <O> --pdf ibuprofene_notice.pdf
```
