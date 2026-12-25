"""Affiche les chunks d'un PDF sans Qdrant ni modèle : pour vérifier le découpage.

Usage :
    python scripts/preview_chunks.py data/raw/ibuprofene_rcp.pdf
    python scripts/preview_chunks.py data/raw/ibuprofene_rcp.pdf --chunk-size 256 --chunk-overlap 32
"""

import argparse
from collections import Counter
from pathlib import Path

import config
from chunking import build_splitter, chunk_document
from pdf_loader import extract_pdf


def main() -> None:
    config.utf8_console()
    parser = argparse.ArgumentParser(description="Aperçu du découpage d'un PDF")
    parser.add_argument("pdf")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--chars", action="store_true", help="compter en caractères (sans tokenizer)")
    args = parser.parse_args()

    if args.chars:
        splitter, length_fn = build_splitter(args.chunk_size, args.chunk_overlap), len
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL_NAME)
        splitter = build_splitter(args.chunk_size, args.chunk_overlap, tokenizer)

        def length_fn(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

    path = Path(args.pdf)
    pages = extract_pdf(path)
    chunks = chunk_document(pages, path.name, splitter, args.chunk_size, length_fn)

    for c in chunks:
        flag = " [TABLEAU]" if c["is_table"] else ""
        size = length_fn(c["content"])
        print(f"\n--- {c['chunk_id']} | p.{c['page']} | {c['rubrique']}{flag} | {size} unités")
        print(c["content"][:400] + ("…" if len(c["content"]) > 400 else ""))

    sizes = [length_fn(c["content"]) for c in chunks]
    print("\n" + "=" * 70)
    n_tables = sum(c["is_table"] for c in chunks)
    print(f"{path.name} : {len(pages)} pages, {len(chunks)} chunks, {n_tables} tableaux")
    if sizes:
        print(f"Taille : min {min(sizes)}, moyenne {sum(sizes) // len(sizes)}, max {max(sizes)}")
    print("Chunks par rubrique :")
    for rubrique, n in Counter(c["rubrique"] for c in chunks).most_common():
        print(f"  {n:3d}  {rubrique}")


if __name__ == "__main__":
    main()
