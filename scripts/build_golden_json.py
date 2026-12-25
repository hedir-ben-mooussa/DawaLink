"""Construit data/benchmark_golden.json (format S3) à partir du Golden Dataset JSONL.

Pour chaque question de data/golden/golden_dataset.jsonl :

    {"id": "q001", "question": "...", "medicament": "paracetamol",
     "ground_truth": "<reponse_attendue>",
     "contexts": ["<texte des chunks des rubriques attendues>", ...]}

Les contexts sont lus dans Qdrant : tous les chunks dont (doc_id, rubrique_num) est attendu,
dans l'ordre (rubrique attendue, puis chunk_index). Ils dépendent donc de la collection
(réglage de chunking) : par défaut celle de QDRANT_COLLECTION_NAME.

collect_contexts() et build_items() sont pures : elles se testent sans Qdrant.

Exemple :
    python scripts/build_golden_json.py --collection dawalink_notices_1024
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

import config
from benchmark_chunking import DEFAULT_GOLDEN, GoldenQuestion, load_golden, normalize_rubrique_num
from ingest import connect_qdrant

DEFAULT_OUTPUT = "data/benchmark_golden.json"
SCROLL_BATCH = 256

RubriqueKey = tuple[str, str]  # (doc_id, rubrique_num)


def index_chunks(payloads: Iterable[Mapping[str, Any]]) -> dict[RubriqueKey, list[str]]:
    """Textes des chunks regroupés par (doc_id, rubrique_num), triés par chunk_index."""
    grouped: dict[RubriqueKey, list[tuple[int, str]]] = {}
    for p in payloads:
        key = (str(p.get("doc_id", "")).lower(), normalize_rubrique_num(p.get("rubrique_num", "")))
        grouped.setdefault(key, []).append((int(p.get("chunk_index", 0)), str(p.get("content", "")).strip()))
    return {key: [text for _, text in sorted(items)] for key, items in grouped.items()}


def collect_contexts(question: GoldenQuestion, chunks: Mapping[RubriqueKey, list[str]]) -> list[str]:
    """Contexts d'une question : chunks des rubriques attendues (ordre stable, sans doublon)."""
    contexts: list[str] = []
    for key in sorted(question.expected):
        for text in chunks.get(key, []):
            if text and text not in contexts:
                contexts.append(text)
    return contexts


def build_items(questions: Sequence[GoldenQuestion], chunks: Mapping[RubriqueKey, list[str]]) -> list[dict]:
    return [
        {
            "id": q.id,
            "question": q.question,
            "medicament": q.medicament,
            "ground_truth": q.reponse_attendue,
            "contexts": collect_contexts(q, chunks),
        }
        for q in questions
    ]


def scroll_payloads(client: QdrantClient, collection: str) -> list[dict]:
    payloads: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=SCROLL_BATCH, offset=offset, with_payload=True, with_vectors=False
        )
        payloads += [p.payload or {} for p in points]
        if offset is None:
            return payloads


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Golden Dataset JSONL → data/benchmark_golden.json (S3).")
    parser.add_argument("--golden", default=DEFAULT_GOLDEN, help=f"JSONL source (défaut : {DEFAULT_GOLDEN})")
    parser.add_argument("--collection", default=config.COLLECTION_NAME, help="Collection Qdrant des contexts")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Fichier écrit (défaut : {DEFAULT_OUTPUT})")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, client_factory=connect_qdrant) -> int:
    config.utf8_console()
    args = parse_args(argv)
    questions = load_golden(args.golden)
    client = client_factory()
    if not client.collection_exists(args.collection):
        print(f"Collection absente de Qdrant : {args.collection}")
        return 1
    items = build_items(questions, index_chunks(scroll_payloads(client, args.collection)))
    empty = [item["id"] for item in items if not item["contexts"]]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_ctx = sum(len(item["contexts"]) for item in items)
    print(f"{output} : {len(items)} questions, {n_ctx} contexts (collection {args.collection})")
    if empty:
        print(f"Sans context (rubrique attendue introuvable) : {', '.join(empty)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
