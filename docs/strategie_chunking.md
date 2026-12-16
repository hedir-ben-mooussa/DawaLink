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

Mesures faites avec `python scripts/preview_chunks.py data/raw/<fichier>.pdf`
(tokenizer `BAAI/bge-m3`, 512 / 64).

| PDF | Pages | Chunks | Tableaux | Taille min / moy / max (tokens) |
| --- | ---: | ---: | ---: | --- |
| amoxicilline_notice.pdf | 13 | 12 | 3 | 24 / 160 / 458 |
| amoxicilline_rcp.pdf | 21 | 26 | 21 | 23 / 265 / 511 |
| ibuprofene_notice.pdf | 21 | 17 | 6 | 9 / 179 / 497 |
| ibuprofene_rcp.pdf | 21 | 17 | 6 | 9 / 179 / 497 |
| metformine_notice.pdf | 11 | 5 | 1 | 26 / 165 / 325 |
| metformine_rcp.pdf | 16 | 17 | 5 | 9 / 146 / 491 |
| omeprazole_notice.pdf | 15 | 6 | 1 | 24 / 161 / 390 |
| omeprazole_rcp.pdf | 23 | 21 | 12 | 9 / 220 / 491 |
| paracetamol_notice.pdf | 11 | 6 | 4 | 93 / 302 / 504 |
| paracetamol_rcp.pdf | 12 | 17 | 7 | 9 / 143 / 489 |
| **Total** | **164** | **144** | **66** | — |

- Nombre de PDF : 10
- Nombre de chunks : 144 (dont 66 marqués « tableau »)
- Aucun chunk ne dépasse 512 tokens (max 511).
- Rubriques reconnues :
  - RCP : 1, 2, 3, 4, 4.1 et les rubriques de fin (9, 10, 11, 12) seulement.
    **4.2 à 4.9, 5.x et 6.x ne sont jamais reconnues** (sauf 4.2 pour le paracétamol).
  - Notices : les titres sont bien numérotés « 1. » à « 6. » dans les PDF, mais seuls
    1 et 2 apparaissent comme rubriques ; la notice paracétamol a ses 6 chunks
    dans « 0 En-tête du document ».

### Anomalies

1. **Pages entières détectées comme tableaux (bloquant).** Sur 139 des 164 pages,
   `page.find_tables()` (pdf_loader.py) prend le cadre de la page imprimée depuis la
   BDPM pour un tableau d'une ligne et trois colonnes. Tout le texte de la page devient
   un « tableau » : les titres de rubriques qu'il contient ne passent jamais par
   `HEADING_RE`, d'où une rubrique bloquée sur la dernière vue (« 4.1 Indications
   thérapeutiques » sur 7 à 13 chunks par RCP, « 3 FORME PHARMACEUTIQUE » sur 23 chunks
   de l'amoxicilline).
2. **Pages perdues (bloquant).** Une telle « page-tableau » se compose d'une ligne
   d'en-tête et d'un séparateur, sans ligne de données. Si elle dépasse 512 tokens,
   `split_table` renvoie une liste vide et la page disparaît. **90 pages perdues sur 164**
   (12 sur 21 pour l'ibuprofène, 14 sur 23 pour l'oméprazole). Le texte conservé va de
   13 % (metformine notice) à 73 % (amoxicilline RCP) du texte du PDF.
3. **ibuprofene_notice.pdf est une copie du RCP** : le texte extrait est identique à
   celui de ibuprofene_rcp.pdf (même titre « 1. DENOMINATION DU MEDICAMENT »). Seul le
   fichier binaire diffère. Il faut télécharger la vraie notice.
4. **Faux titres** (ligne commençant par un nombre et une majuscule) :
   - adresses : « 21 AGION ANARGYRON ST. » (metformine notice), « 22 QUAI GALLIENI »
     (oméprazole notice) ; aussi « 37 RUE SAINT ROMAIN », « 2 RUE DU PRESSOIR VERT »,
     « 56 ROUTE DE CHOISY », masqués aujourd'hui par l'anomalie 1 ;
   - liste numérotée « Conseils / éducation sanitaire » de la notice amoxicilline
     (« 1. Il est très important de respecter la dose… » à « 5. S'il vous reste des
     antibiotiques… ») prise pour les rubriques 1 à 5.
   - Le sommaire en tête de notice (« 1. Qu'est-ce que… » à « 6. Contenu… ») ouvre aussi
     les rubriques avant le vrai texte.
5. **Titres coupés** : un titre sur deux lignes n'en garde que la première
   (« 12 INSTRUCTIONS POUR LA PREPARATION DES »).
6. **En-têtes de tableaux** : la répétition de l'en-tête fonctionne (jusqu'à 3 morceaux
   pour un tableau de l'oméprazole), mais pour les pages-tableaux « l'en-tête » répété
   est la première ligne de texte de la page, pas un vrai en-tête de colonnes.
   Seuls 19 des 66 chunks « tableau » sont de vrais tableaux à plusieurs colonnes.

### Corrections proposées (chunking.py et pdf_loader.py non modifiés)

1. `pdf_loader._extract_page` : ignorer un tableau qui couvre presque toute la page
   (surface > 70 % de `page.rect`) ou qui n'a qu'une ligne ; son texte repasse alors
   par les blocs de texte et la détection des titres.
2. `split_table` : ne jamais renvoyer une liste vide ; si le tableau n'a pas de ligne de
   données ou si une ligne seule dépasse `max_len`, découper son texte avec le découpeur
   récursif.
3. `HEADING_RE` : n'accepter que les numéros de rubriques attendus (1 à 12 pour un RCP,
   1 à 6 pour une notice, sous-rubriques 4.x à 6.x) et exiger un numéro croissant ;
   pour les notices, reconnaître les titres par leur formulation
   (« Qu'est-ce que », « Quelles sont », « Comment prendre », « Quels sont »,
   « Comment conserver », « Contenu de l'emballage ») et ignorer le sommaire.
4. Recoller la ligne suivante à un titre en majuscules qui ne se termine pas.
5. Remplacer `data/raw/ibuprofene_notice.pdf` par la vraie notice.
