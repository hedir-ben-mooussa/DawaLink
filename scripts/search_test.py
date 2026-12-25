"""Recherche de test dans une collection Qdrant : question → bge-m3 → top-k chunks.

La question est encodée par le même modèle que l'ingestion (vecteur normalisé, distance Cosine),
puis cherchée dans Qdrant, avec un filtre optionnel sur le médicament et la catégorie.

search() reçoit un vecteur déjà calculé : elle se teste sans modèle, avec QdrantClient(":memory:").

Exemples :
    python scripts/search_test.py "L'ibuprofène pendant la grossesse ?" --medicament ibuprofene
    python scripts/search_test.py "posologie adulte" --category rcp --top-k 3
    python scripts/search_test.py "posologie adulte" --collection dawalink_notices_256
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any

from qdrant_client import QdrantClient, models

import config
from ingest import connect_qdrant, load_embedder

SNIPPET_CHARS = 150
CATEGORIES = ("rcp", "notice")


def build_filter(medicament: str | None = None, category: str | None = None) -> models.Filter | None:
    """Filtre Qdrant sur medicament et/ou category (valeurs en minuscules, comme le payload)."""
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value.lower()))
        for key, value in (("medicament", medicament), ("category", category))
        if value
    ]
    return models.Filter(must=conditions) if conditions else None


def search(
    client: QdrantClient,
    collection: str,
    vector: Sequence[float],
    top_k: int,
    medicament: str | None = None,
    category: str | None = None,
) -> list[models.ScoredPoint]:
    """Les top_k points les plus proches du vecteur, par score décroissant, payload inclus."""
    return client.query_points(
        collection,
        query=list(vector),
        query_filter=build_filter(medicament, category),
        limit=top_k,
        with_payload=True,
    ).points


def format_result(rank: int, point: models.ScoredPoint) -> str:
    payload = point.payload or {}
    snippet = " ".join(str(payload.get("content", "")).split())[:SNIPPET_CHARS]
    return (
        f"{rank:>2}. score={point.score:.4f} | {payload.get('doc_id')} | {payload.get('category')} | "
        f"{payload.get('rubrique')} | p.{payload.get('page')}\n    {snippet}"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cherche une question dans une collection Qdrant.")
    parser.add_argument("question", help="Question en langage naturel")
    parser.add_argument(
        "--collection",
        default=config.COLLECTION_NAME,
        help=f"Collection Qdrant (défaut : {config.COLLECTION_NAME})",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Nombre de résultats (défaut : 5)")
    parser.add_argument("--medicament", help="Filtre sur le médicament (ex. ibuprofene)")
    parser.add_argument("--category", choices=CATEGORIES, help="Filtre sur le type de document")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k doit être >= 1")
    return args


def main(
    argv: Sequence[str] | None = None,
    *,
    embedder_loader: Callable[[str], Any] = load_embedder,
    client_factory: Callable[[], QdrantClient] = connect_qdrant,
    log: Callable[[str], None] = print,
) -> int:
    config.utf8_console()
    args = parse_args(argv)
    client = client_factory()
    if not client.collection_exists(args.collection):
        log(f"Collection absente de Qdrant : {args.collection}")
        return 1

    vector = embedder_loader(config.EMBEDDING_MODEL_NAME).embed([args.question])[0]
    results = search(client, args.collection, vector, args.top_k, args.medicament, args.category)

    filters = ", ".join(
        f"{key}={value}"
        for key, value in (("medicament", args.medicament), ("category", args.category))
        if value
    )
    log(f"Question   : {args.question}")
    log(f"Collection : {args.collection} | top-{args.top_k}" + (f" | filtre : {filters}" if filters else ""))
    if not results:
        log("Aucun résultat.")
    for rank, point in enumerate(results, start=1):
        log(format_result(rank, point))
    return 0


if __name__ == "__main__":
    sys.exit(main())
