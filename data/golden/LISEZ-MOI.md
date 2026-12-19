# Golden Dataset

Questions de référence pour mesurer la recherche de DawaLink (Recall@k, MRR) avec
`scripts/benchmark_chunking.py`. **Statut : brouillon, en cours de vérification.**

## Format

`golden_dataset.jsonl` : une question JSON par ligne (UTF-8).

```json
{"id": "q001", "question": "...", "medicament": "paracetamol",
 "expected": [{"doc_id": "paracetamol_rcp", "rubrique_num": "4.2"}, {"doc_id": "paracetamol_notice", "rubrique_num": "3"}],
 "reponse_attendue": "...", "page": 2}
```

| Champ | Rôle |
| --- | --- |
| `id` | Identifiant unique (`q001` à `q030`) |
| `question` | La question telle qu'un pharmacien la poserait, avec ses mots |
| `medicament` | `paracetamol`, `ibuprofene`, `amoxicilline`, `omeprazole` ou `metformine` ; la recherche est filtrée dessus |
| `expected` | Rubriques qui répondent : `doc_id` = nom du PDF sans `.pdf`, `rubrique_num` = numéro de rubrique (`4.6` dans un RCP, `2` dans une notice). Quand le RCP et la notice répondent tous les deux, les deux sont listés |
| `reponse_attendue` | Réponse courte, reformulée, tirée uniquement du PDF ; elle servira à évaluer la génération |
| `page` | Page du PDF où se trouve le passage principal (celui de la première rubrique de `expected`) |

## Règle de pertinence

Un résultat de recherche est **pertinent s'il a le même `doc_id` et le même `rubrique_num`**
qu'une entrée de `expected`. On compare des rubriques et non des `chunk_id`, parce que les
chunks changent d'une collection (réglage de chunking) à l'autre.

## Contenu

30 questions : 6 par médicament, 4 dont le passage principal est dans le RCP et 2 dont il est dans la notice.

| Médicament | Spécialité | Questions | RCP | Notice |
| --- | --- | ---: | ---: | ---: |
| paracetamol | DOLIPRANE 1000 mg | 6 (q001-q006) | 4 | 2 |
| ibuprofene | IBUPROFENE BIOGARAN 400 mg | 6 (q007-q012) | 4 | 2 |
| amoxicilline | AMOXICILLINE EG 1 g | 6 (q013-q018) | 4 | 2 |
| omeprazole | OMEPRAZOLE CRISTERS LAB 20 mg | 6 (q019-q024) | 4 | 2 |
| metformine | GLUCOPHAGE 850 mg | 6 (q025-q030) | 4 | 2 |

22 questions ont plusieurs rubriques attendues (RCP et notice, ou deux rubriques du RCP).

| Type de question | Nombre | Questions |
| --- | ---: | --- |
| Interactions | 5 | q004, q009, q016, q020, q026 |
| Grossesse / allaitement | 4 | q005, q011, q015, q022 |
| Posologie adulte | 3 | q001, q007, q019 |
| Posologie en insuffisance rénale | 3 | q002, q013, q025 |
| Contre-indications | 3 | q008, q014, q021 |
| Effets indésirables | 3 | q018, q029, q030 |
| Surdosage | 3 | q003, q010, q028 |
| Posologie enfant | 2 | q017, q027 |
| Durée de traitement / mode de prise | 2 | q006, q023 |
| Conservation | 2 | q012, q024 |

## Vérifications

`python scripts/check_golden.py [fichier]` contrôle chaque ligne (code de sortie 1 en cas d'erreur) : JSON valide, `id` unique, chaque `doc_id`
correspond à un PDF de `data/raw`, chaque `rubrique_num` existe dans ce document d'après
`chunking.chunk_document`, `medicament` correspond au `doc_id`, `page` tombe dans la première
rubrique attendue, et le fichier est lu sans erreur par `benchmark_chunking.load_golden`.
Les réponses attendues sont relues à la main contre les PDF.

## Utilisation

```
python scripts/benchmark_chunking.py                     # lit ce fichier par défaut
python scripts/benchmark_chunking.py --golden data/golden/golden_dataset.jsonl
```
