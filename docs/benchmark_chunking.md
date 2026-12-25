# Benchmark du chunking

- Date : 2026-12-25 15:07
- Golden Dataset : `data/golden/golden_dataset.jsonl` (30 questions)
- Recherche : top-5, filtre `medicament` quand la question en a un
- Pertinent = même `doc_id` et même `rubrique_num` qu'une rubrique attendue
- Objectif (fiche de cadrage) : Recall@5 ≥ 80 %

| Collection | Réglage (chunk-size / overlap) | Points | Recall@1 | Recall@3 | Recall@5 | MRR | Temps moyen de recherche | Recall@5 ≥ 80 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dawalink_notices | 512 / 64 | 408 | 83.3 % | 90.0 % | 93.3 % | 0.869 | 24.4 ms | oui |
| dawalink_notices_256 | 256 / 32 | 550 | 86.7 % | 90.0 % | 90.0 % | 0.883 | 17.5 ms | oui |
| dawalink_notices_1024 | 1024 / 128 | 357 | 86.7 % | 93.3 % | 96.7 % | 0.896 | 24.6 ms | oui |

## Questions ratées par dawalink_notices (512 / 64)

Aucune rubrique attendue dans le top-5.

| Id | Question | Attendu | Trouvé (top-3) |
| --- | --- | --- | --- |
| q021 | Dans quels cas ne faut-il jamais donner d'oméprazole ? | omeprazole_notice 2, omeprazole_rcp 4.3 | omeprazole_rcp 4.2, omeprazole_rcp 5.2, omeprazole_rcp 4.8 |
| q028 | Que risque un patient qui a avalé une grosse quantité de metformine ? | metformine_rcp 4.9 | metformine_rcp 4.4, metformine_rcp 4.6, metformine_rcp 4.4 |
