"""Affiche les chunks d'un PDF sans Qdrant ni modèle : pour vérifier le découpage.

Usage :
    python scripts/preview_chunks.py data/raw/ibuprofene_rcp.pdf
    python scripts/preview_chunks.py data/raw/ibuprofene_rcp.pdf --chunk-size 256 --chunk-overlap 32
    python scripts/preview_chunks.py data/raw/ibuprofene_rcp.pdf --chars   # sans tokenizer
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import config
from chunking import PageItem, build_splitter, chunk_document
from ingest import load_tokenizer, token_length_fn
from pdf_loader import extract_pdf


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aperçu du découpage d'un PDF")
    parser.add_argument("pdf")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--chars", action="store_true", help="compter en caractères (sans tokenizer)")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    tokenizer_loader: Callable[[str], Any] = load_tokenizer,
    extractor: Callable[[Path], list[list[PageItem]]] = extract_pdf,
    log: Callable[[str], None] = print,
) -> int:
    args = parse_args(argv)
    length_fn: Callable[[str], int] = len
    if args.chars:
        splitter = build_splitter(args.chunk_size, args.chunk_overlap)
    else:
        tokenizer = tokenizer_loader(config.EMBEDDING_MODEL_NAME)
        splitter = build_splitter(args.chunk_size, args.chunk_overlap, tokenizer)
        length_fn = token_length_fn(tokenizer)

    path = Path(args.pdf)
    pages = extractor(path)
    chunks = chunk_document(pages, path.name, splitter, args.chunk_size, length_fn)

    for c in chunks:
        flag = " [TABLEAU]" if c["is_table"] else ""
        size = length_fn(c["content"])
        log(f"\n--- {c['chunk_id']} | p.{c['page']} | {c['rubrique']}{flag} | {size} unités")
        log(c["content"][:400] + ("…" if len(c["content"]) > 400 else ""))

    sizes = [length_fn(c["content"]) for c in chunks]
    log("\n" + "=" * 70)
    n_tables = sum(c["is_table"] for c in chunks)
    log(f"{path.name} : {len(pages)} pages, {len(chunks)} chunks, {n_tables} tableaux")
    if sizes:
        log(f"Taille : min {min(sizes)}, moyenne {sum(sizes) // len(sizes)}, max {max(sizes)}")
    log("Chunks par rubrique :")
    for rubrique, n in Counter(c["rubrique"] for c in chunks).most_common():
        log(f"  {n:3d}  {rubrique}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
