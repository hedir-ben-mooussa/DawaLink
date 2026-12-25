"""Ingestion des RCP et notices dans Qdrant.

PDF → extract_pdf() → chunk_document() → embeddings normalisés → upsert Qdrant.

La réingestion est idempotente : les anciens points d'un document sont supprimés (filtre sur
doc_id) avant l'upsert de ses nouveaux points, dont l'id est point_id(doc_id, chunk_index).

Le chargement du modèle (load_tokenizer, load_embedder) et la connexion à Qdrant
(connect_qdrant) sont isolés : main() les reçoit en paramètres, ce qui permet de tester la
logique avec un faux embedder et QdrantClient(":memory:").

Exemples :
    python scripts/ingest.py --dry-run
    python scripts/ingest.py --pdf paracetamol_rcp.pdf
    python scripts/ingest.py --collection <nom> --chunk-size 256 --chunk-overlap 32 --recreate
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

import config
from chunking import build_splitter, chunk_document, point_id, text_for_embedding
from pdf_loader import extract_pdf

EMBED_BATCH_SIZE = 32
UPSERT_BATCH_SIZE = 128
INDEXED_FIELDS = ("medicament", "category", "rubrique_num", "doc_id")


class Embedder(Protocol):
    """Ce dont l'ingestion a besoin du modèle : sa dimension et des vecteurs normalisés."""

    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class Report:
    collection: str
    setting: str
    chunks: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    duration: float = 0.0


def setting_label(collection: str, chunk_size: int, chunk_overlap: int) -> str:
    """« dawalink_notices — 512/64 » : collection et réglage, pour le benchmark."""
    return f"{collection} — {chunk_size}/{chunk_overlap}"


# --------------------------------------------------------------------------- modèle et Qdrant


def load_tokenizer(model_name: str) -> Any:
    """Tokenizer seul (quelques Mo), sans les poids du modèle : suffit pour --dry-run."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


class SentenceTransformerEmbedder:
    """Modèle sentence-transformers ; vecteurs normalisés (distance Cosine)."""

    def __init__(self, model_name: str, batch_size: int = EMBED_BATCH_SIZE) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.tokenizer = self.model.tokenizer
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"{model_name} : dimension des embeddings inconnue")
        self.dimension = int(dimension)
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()


def load_embedder(model_name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name)


def connect_qdrant(host: str = config.QDRANT_HOST, port: int = config.QDRANT_PORT) -> QdrantClient:
    return QdrantClient(host=host, port=port)


# --------------------------------------------------------------------------- logique


def token_length_fn(tokenizer: Any) -> Callable[[str], int]:
    """Longueur en tokens, comptée comme preview_chunks.py (sans tokens spéciaux)."""

    def length(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return length


def list_pdfs(raw_dir: Path, pdf: str | None = None) -> list[Path]:
    """Tous les PDF de raw_dir triés par nom, ou le seul PDF demandé (chemin ou nom de fichier)."""
    if pdf is None:
        return sorted(raw_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    path = Path(pdf)
    if not path.exists() and (raw_dir / pdf).exists():
        path = raw_dir / pdf
    if not path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf}")
    return [path]


def chunk_pdf(path: Path, tokenizer: Any, chunk_size: int, chunk_overlap: int) -> list[dict]:
    splitter = build_splitter(chunk_size, chunk_overlap, tokenizer)
    return chunk_document(extract_pdf(path), path.name, splitter, chunk_size, token_length_fn(tokenizer))


def ensure_collection(client: QdrantClient, name: str, dimension: int, recreate: bool = False) -> None:
    """Crée la collection (Cosine) et ses index de payload si elle n'existe pas."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        return
    client.create_collection(
        name, vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE)
    )
    for field_name in INDEXED_FIELDS:
        client.create_payload_index(name, field_name, field_schema=models.PayloadSchemaType.KEYWORD)


def doc_filter(doc_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


def upsert_chunks(
    client: QdrantClient,
    collection: str,
    chunks: list[dict],
    embedder: Embedder,
    now: datetime | None = None,
) -> int:
    """Remplace tous les points d'un document par ses nouveaux chunks ; renvoie leur nombre."""
    if not chunks:
        return 0
    doc_ids = {chunk["doc_id"] for chunk in chunks}
    if len(doc_ids) != 1:
        raise ValueError(f"upsert_chunks attend les chunks d'un seul document, reçu : {sorted(doc_ids)}")
    doc_id = doc_ids.pop()
    ingested_at = (now or datetime.now(UTC)).isoformat()

    # Embeddings d'abord : si le modèle échoue, les anciens points du document restent en place.
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        vectors += embedder.embed([text_for_embedding(c) for c in batch])

    points = [
        models.PointStruct(
            id=point_id(doc_id, chunk["chunk_index"]),
            vector=vector,
            payload={**chunk, "ingested_at": ingested_at},
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.delete(collection, points_selector=models.FilterSelector(filter=doc_filter(doc_id)), wait=True)
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(collection, points=points[start : start + UPSERT_BATCH_SIZE], wait=True)
    return len(points)


# --------------------------------------------------------------------------- ligne de commande


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default = setting_label(config.COLLECTION_NAME, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    parser = argparse.ArgumentParser(
        description=f"Ingère les PDF de {config.RAW_DATA_DIR} dans Qdrant. Par défaut : {default}.",
    )
    parser.add_argument(
        "--collection",
        default=config.COLLECTION_NAME,
        help=f"Collection Qdrant (défaut : {config.COLLECTION_NAME})",
    )
    parser.add_argument("--pdf", help=f"Un seul PDF : chemin, ou nom de fichier dans {config.RAW_DATA_DIR}")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=config.CHUNK_SIZE,
        help=f"Taille max d'un chunk en tokens (défaut : {config.CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=config.CHUNK_OVERLAP,
        help=f"Chevauchement en tokens (défaut : {config.CHUNK_OVERLAP})",
    )
    parser.add_argument("--recreate", action="store_true", help="Supprime puis recrée la collection")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Découpe et compte les chunks par PDF, sans modèle d'embeddings ni Qdrant",
    )
    parser.add_argument("--raw-dir", default=config.RAW_DATA_DIR, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("il faut 0 <= --chunk-overlap < --chunk-size")
    return args


def run(
    args: argparse.Namespace,
    *,
    tokenizer_loader: Callable[[str], Any] = load_tokenizer,
    embedder_loader: Callable[[str], Any] = load_embedder,
    client_factory: Callable[[], QdrantClient] = connect_qdrant,
    log: Callable[[str], None] = print,
) -> Report:
    started = time.perf_counter()
    report = Report(args.collection, setting_label(args.collection, args.chunk_size, args.chunk_overlap))
    pdfs = list_pdfs(Path(args.raw_dir), args.pdf)
    mode = "dry-run" if args.dry_run else "ingestion"
    log(f"{mode} : {len(pdfs)} PDF → {report.setting}")

    client: QdrantClient | None = None
    embedder: Any = None
    if args.dry_run:
        tokenizer = tokenizer_loader(config.EMBEDDING_MODEL_NAME)
    else:
        embedder = embedder_loader(config.EMBEDDING_MODEL_NAME)
        tokenizer = embedder.tokenizer
        client = client_factory()
        ensure_collection(client, args.collection, embedder.dimension, recreate=args.recreate)

    for path in pdfs:
        try:
            chunks = chunk_pdf(path, tokenizer, args.chunk_size, args.chunk_overlap)
            if client is not None:
                upsert_chunks(client, args.collection, chunks, embedder)
            report.chunks[path.name] = len(chunks)
            log(f"  {path.name:<28} {len(chunks):>5} chunks")
        except Exception as exc:  # un PDF en échec ne bloque pas les autres
            report.errors[path.name] = f"{type(exc).__name__}: {exc}"
            log(f"  ERREUR {path.name} : {report.errors[path.name]}")

    report.duration = time.perf_counter() - started
    log(format_summary(report, dry_run=args.dry_run))
    return report


def format_summary(report: Report, dry_run: bool = False) -> str:
    total = sum(report.chunks.values())
    lines = [
        "",
        "Résumé" + (" (dry-run : rien n'a été écrit dans Qdrant)" if dry_run else ""),
        f"  Collection   : {report.setting}",
        f"  PDF traités  : {len(report.chunks)}"
        + (f", en erreur : {len(report.errors)}" if report.errors else ""),
        *(f"    {name:<28} {count:>5}" for name, count in report.chunks.items()),
        f"  Total chunks : {total}",
        f"  Durée        : {report.duration:.1f} s",
    ]
    lines += [f"  ERREUR {name} : {error}" for name, error in report.errors.items()]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    config.utf8_console()
    report = run(parse_args(argv))
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
