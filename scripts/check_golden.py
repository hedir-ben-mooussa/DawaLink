"""Vérifie un Golden Dataset (JSONL) contre les PDF du corpus, sans Qdrant ni modèle.

Contrôles, pour chaque ligne :
- JSON valide, champs id, question, medicament, expected, reponse_attendue, page présents ;
- id unique dans le fichier ;
- chaque doc_id de expected correspond à un PDF de data/raw (doc_id = nom du fichier sans .pdf) ;
- chaque rubrique_num existe dans ce document, d'après chunking.chunk_document ;
- medicament cohérent avec le doc_id (chunking.parse_filename) ;
- page comprise dans les pages de la première rubrique attendue (le passage principal) ;
- enfin, le fichier entier est lu sans erreur par benchmark_chunking.load_golden.

La répartition par médicament et par type de document est affichée pour information.

Usage :
    python scripts/check_golden.py                                  # data/golden/golden_dataset.jsonl
    python scripts/check_golden.py tests/golden_example.jsonl --raw-dir data/raw

Code de sortie : 0 si tout est correct, 1 sinon.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import config
from benchmark_chunking import DEFAULT_GOLDEN, load_golden, normalize_rubrique_num
from chunking import build_splitter, chunk_document, parse_filename
from pdf_loader import extract_pdf

REQUIRED_FIELDS = ("id", "question", "medicament", "expected", "reponse_attendue", "page")
# Des chunks très grands suffisent : seules les rubriques et leurs pages comptent ici.
INDEX_CHUNK_SIZE = 100_000

# doc_id -> rubrique_num -> pages où la rubrique apparaît
DocIndex = dict[str, dict[str, set[int]]]


def index_documents(chunks: Iterable[dict]) -> DocIndex:
    """Regroupe des chunks (payloads de chunk_document) en doc_id → rubrique_num → pages."""
    index: DocIndex = defaultdict(lambda: defaultdict(set))
    for chunk in chunks:
        index[chunk["doc_id"]][normalize_rubrique_num(chunk["rubrique_num"])].add(int(chunk["page"]))
    return {doc: dict(rubriques) for doc, rubriques in index.items()}


def chunk_pdfs(raw_dir: Path, extractor: Callable[[Path], Any] = extract_pdf) -> list[dict]:
    """Découpe tous les PDF de raw_dir avec chunk_document, comme l'ingestion."""
    splitter = build_splitter(INDEX_CHUNK_SIZE, 0)
    chunks: list[dict] = []
    for pdf in sorted(raw_dir.glob("*.pdf"), key=lambda p: p.name.lower()):
        chunks += chunk_document(extractor(pdf), pdf.name, splitter, INDEX_CHUNK_SIZE)
    return chunks


def _check_item(item: Any, docs: DocIndex) -> list[str]:
    if not isinstance(item, dict):
        return ["la ligne n'est pas un objet JSON"]
    errors = [f"champ manquant : {name}" for name in REQUIRED_FIELDS if name not in item]
    if errors:
        return errors
    expected, medicament = item["expected"], str(item["medicament"]).lower()
    if not isinstance(expected, list) or not expected:
        return ["expected doit être une liste non vide"]
    for entry in expected:
        if not isinstance(entry, dict) or "doc_id" not in entry or "rubrique_num" not in entry:
            errors.append(f"entrée de expected invalide : {entry!r}")
            continue
        doc_id = str(entry["doc_id"]).lower()
        num = normalize_rubrique_num(entry["rubrique_num"])
        if doc_id not in docs:
            errors.append(f"doc_id {doc_id} : aucun PDF {doc_id}.pdf dans le corpus")
            continue
        if num not in docs[doc_id]:
            errors.append(f"rubrique {num} absente de {doc_id}")
        if parse_filename(f"{doc_id}.pdf")[0] != medicament:
            errors.append(f"medicament {medicament} incohérent avec {doc_id}")
    if errors:
        return errors
    page = item["page"]
    first = expected[0]
    pages = docs[str(first["doc_id"]).lower()][normalize_rubrique_num(first["rubrique_num"])]
    if not isinstance(page, int) or isinstance(page, bool):
        errors.append(f"page doit être un entier : {page!r}")
    elif page not in pages:
        errors.append(
            f"page {page} hors de {first['doc_id']} {first['rubrique_num']} (pages {sorted(pages)})"
        )
    return errors


def check_lines(lines: Sequence[str], docs: DocIndex) -> list[str]:
    """Contrôle chaque ligne JSONL ; renvoie les erreurs (« ligne N (id) : … »)."""
    errors: list[str] = []
    seen: dict[str, int] = {}
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"ligne {line_no} : JSON invalide ({exc})")
            continue
        qid = str(item.get("id", "?")) if isinstance(item, dict) else "?"
        if isinstance(item, dict) and "id" in item:
            if qid in seen:
                errors.append(f"ligne {line_no} ({qid}) : id déjà utilisé ligne {seen[qid]}")
            else:
                seen[qid] = line_no
        errors += [f"ligne {line_no} ({qid}) : {msg}" for msg in _check_item(item, docs)]
    return errors


def distribution(lines: Sequence[str]) -> dict[str, Counter]:
    """Médicament → nombre de questions par type de document de la première rubrique attendue."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for line in lines:
        try:
            item = json.loads(line)
            kind = parse_filename(f"{item['expected'][0]['doc_id']}.pdf")[1]
            counts[str(item["medicament"]).lower()][kind] += 1
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            continue
    return dict(counts)


def check_file(path: Path, docs: DocIndex) -> list[str]:
    """Toutes les erreurs du fichier, y compris celles de benchmark_chunking.load_golden."""
    errors = check_lines(path.read_text(encoding="utf-8").splitlines(), docs)
    try:
        load_golden(path)
    except ValueError as exc:
        errors.append(f"benchmark_chunking.load_golden refuse le fichier : {exc}")
    return errors


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vérifie un Golden Dataset contre les PDF du corpus.")
    parser.add_argument(
        "golden", nargs="?", default=DEFAULT_GOLDEN, help=f"Fichier JSONL (défaut : {DEFAULT_GOLDEN})"
    )
    parser.add_argument(
        "--raw-dir", default=config.RAW_DATA_DIR, help=f"Dossier des PDF (défaut : {config.RAW_DATA_DIR})"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, chunker: Callable[[Path], list[dict]] = chunk_pdfs) -> int:
    config.utf8_console()
    args = parse_args(argv)
    path = Path(args.golden)
    if not path.exists():
        print(f"Fichier introuvable : {path}")
        return 1
    docs = index_documents(chunker(Path(args.raw_dir)))
    errors = check_file(path, docs)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    print(f"{path} : {len(lines)} questions, {len(docs)} documents dans {args.raw_dir}")
    for medicament, counts in sorted(distribution(lines).items()):
        detail = ", ".join(f"{kind} {n}" for kind, n in sorted(counts.items()))
        print(f"  {medicament:<14} {sum(counts.values())} questions ({detail})")
    if errors:
        print(f"{len(errors)} erreur(s) :")
        print("\n".join(f"  - {e}" for e in errors))
        return 1
    print("OK : aucune erreur.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
