"""Benchmark des réglages de chunking : Recall@1/3/5 et MRR de chaque collection Qdrant.

Golden Dataset : un fichier JSONL (une question JSON par ligne), par défaut
data/golden/golden_dataset.jsonl :

    {"id": "q001", "question": "...", "medicament": "ibuprofene",
     "expected": [{"doc_id": "ibuprofene_rcp", "rubrique_num": "4.6"}], "reponse_attendue": "..."}

- id, question, expected : obligatoires ; expected contient au moins une rubrique attendue ;
- medicament : optionnel ; s'il est présent, la recherche est filtrée sur ce médicament ;
- reponse_attendue : optionnelle, non utilisée ici (servira à l'évaluation de la génération).

Un résultat est pertinent s'il a le même doc_id ET le même rubrique_num qu'une entrée de expected.
On compare des rubriques, pas des chunk_id : les chunks diffèrent d'une collection à l'autre.

Recall@k = part des questions dont au moins un des k premiers résultats est pertinent.
MRR      = moyenne de 1 / rang du premier résultat pertinent (0 s'il n'y en a pas dans le top-k).

recall_at_k() et mrr() sont des fonctions pures ; run() reçoit le modèle et Qdrant en paramètres.

Exemples :
    python scripts/benchmark_chunking.py
    python scripts/benchmark_chunking.py --golden tests/golden_example.jsonl --output /tmp/bench.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

import config
from ingest import connect_qdrant, load_embedder
from search_test import search

DEFAULT_GOLDEN = "data/golden/golden_dataset.jsonl"
DEFAULT_OUTPUT = "docs/benchmark_chunking.md"
# Réglage de chaque collection, tel qu'ingéré à l'étape 7 (Qdrant ne le stocke pas).
SETTINGS = {
    "dawalink_notices": "512 / 64",
    "dawalink_notices_256": "256 / 32",
    "dawalink_notices_1024": "1024 / 128",
}
DEFAULT_COLLECTIONS = tuple(SETTINGS)
REFERENCE_COLLECTION = "dawalink_notices"  # 512/64 : ses questions ratées sont listées
RECALL_KS = (1, 3, 5)
TARGET_RECALL_AT_5 = 0.80


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    question: str
    expected: frozenset[tuple[str, str]]  # (doc_id, rubrique_num)
    medicament: str | None = None
    reponse_attendue: str = ""


@dataclass
class CollectionResult:
    collection: str
    setting: str
    points: int
    recall: dict[int, float]
    mrr: float
    avg_search_ms: float
    missed: list[tuple[GoldenQuestion, list[str]]] = field(default_factory=list)  # question, top-3 trouvé


@dataclass
class BenchmarkReport:
    golden: str
    n_questions: int
    top_k: int
    results: list[CollectionResult] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    date: datetime = field(default_factory=datetime.now)


# --------------------------------------------------------------------------- métriques (pures)


def _first_hit(relevances: Sequence[bool]) -> int | None:
    """Rang (à partir de 1) du premier résultat pertinent, ou None."""
    return next((rank for rank, hit in enumerate(relevances, start=1) if hit), None)


def recall_at_k(relevances: Sequence[Sequence[bool]], k: int) -> float:
    """Part des questions avec au moins un résultat pertinent dans les k premiers."""
    if not relevances:
        return 0.0
    return sum(any(r[:k]) for r in relevances) / len(relevances)


def mrr(relevances: Sequence[Sequence[bool]]) -> float:
    """Mean Reciprocal Rank : moyenne de 1 / rang du premier pertinent (0 si aucun)."""
    if not relevances:
        return 0.0
    return sum(1 / rank if (rank := _first_hit(r)) else 0.0 for r in relevances) / len(relevances)


def normalize_rubrique_num(value: Any) -> str:
    """« 4.6. » ou 4.6 → « 4.6 »."""
    return str(value).strip().rstrip(".")


def is_relevant(payload: dict, expected: frozenset[tuple[str, str]]) -> bool:
    key = (str(payload.get("doc_id", "")).lower(), normalize_rubrique_num(payload.get("rubrique_num", "")))
    return key in expected


# --------------------------------------------------------------------------- Golden Dataset


def load_golden(path: str | Path) -> list[GoldenQuestion]:
    """Lit le JSONL ; une ligne invalide lève ValueError avec son numéro."""
    questions: list[GoldenQuestion] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            expected = frozenset(
                (str(e["doc_id"]).lower(), normalize_rubrique_num(e["rubrique_num"]))
                for e in item["expected"]
            )
            if not expected:
                raise ValueError("expected est vide")
            medicament = item.get("medicament")
            questions.append(
                GoldenQuestion(
                    id=str(item["id"]),
                    question=str(item["question"]),
                    expected=expected,
                    medicament=str(medicament).lower() if medicament else None,
                    reponse_attendue=str(item.get("reponse_attendue", "")),
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}, ligne {line_no} : {type(exc).__name__}: {exc}") from exc
    return questions


# --------------------------------------------------------------------------- benchmark


def evaluate_collection(
    client: QdrantClient,
    collection: str,
    questions: Sequence[GoldenQuestion],
    vectors: Sequence[Sequence[float]],
    top_k: int,
) -> CollectionResult:
    relevances: list[list[bool]] = []
    missed: list[tuple[GoldenQuestion, list[str]]] = []
    elapsed = 0.0
    for question, vector in zip(questions, vectors, strict=True):
        started = time.perf_counter()
        points = search(client, collection, vector, top_k, medicament=question.medicament)
        elapsed += time.perf_counter() - started
        payloads = [p.payload or {} for p in points]
        hits = [is_relevant(p, question.expected) for p in payloads]
        relevances.append(hits)
        if not any(hits[:5]):
            found = [
                f"{p.get('doc_id')} {normalize_rubrique_num(p.get('rubrique_num', ''))}" for p in payloads
            ]
            missed.append((question, found[:3]))
    return CollectionResult(
        collection=collection,
        setting=SETTINGS.get(collection, "?"),
        points=client.count(collection, exact=True).count,
        recall={k: recall_at_k(relevances, k) for k in RECALL_KS},
        mrr=mrr(relevances),
        avg_search_ms=1000 * elapsed / len(questions) if questions else 0.0,
        missed=missed,
    )


def run(
    args: argparse.Namespace,
    *,
    embedder_loader: Callable[[str], Any] = load_embedder,
    client_factory: Callable[[], QdrantClient] = connect_qdrant,
    log: Callable[[str], None] = print,
) -> BenchmarkReport:
    questions = load_golden(args.golden)
    report = BenchmarkReport(golden=str(args.golden), n_questions=len(questions), top_k=args.top_k)
    if not questions:
        log(f"Golden Dataset vide : {args.golden}")
        return report
    client = client_factory()
    present = []
    for collection in args.collections:
        if client.collection_exists(collection):
            present.append(collection)
        else:
            report.missing.append(collection)
            log(f"Collection absente de Qdrant, ignorée : {collection}")
    if not present:
        return report

    # Les questions sont encodées une seule fois : le modèle est le même pour toutes les collections.
    vectors = embedder_loader(config.EMBEDDING_MODEL_NAME).embed([q.question for q in questions])
    for collection in present:
        report.results.append(evaluate_collection(client, collection, questions, vectors, args.top_k))
    return report


# --------------------------------------------------------------------------- sorties


def _pct(value: float) -> str:
    return f"{100 * value:.1f} %"


def _target(result: CollectionResult) -> str:
    return "oui" if result.recall[5] >= TARGET_RECALL_AT_5 else "non"


def format_table(report: BenchmarkReport) -> str:
    header = (
        f"{'Collection':<24} {'Réglage':<11} {'Points':>6} {'R@1':>8} {'R@3':>8} {'R@5':>8} "
        f"{'MRR':>6} {'ms/req':>7} {'R@5≥80%':>8}"
    )
    lines = [
        f"Benchmark : {report.n_questions} questions ({report.golden}), top-{report.top_k}",
        header,
        "-" * len(header),
    ]
    for r in report.results:
        lines.append(
            f"{r.collection:<24} {r.setting:<11} {r.points:>6} {_pct(r.recall[1]):>8} {_pct(r.recall[3]):>8} "
            f"{_pct(r.recall[5]):>8} {r.mrr:>6.3f} {r.avg_search_ms:>7.1f} {_target(r):>8}"
        )
    lines += [f"Absente (ignorée) : {name}" for name in report.missing]
    return "\n".join(lines)


def to_markdown(report: BenchmarkReport) -> str:
    target = f"{TARGET_RECALL_AT_5:.0%}".replace("%", " %")
    lines = [
        "# Benchmark du chunking",
        "",
        f"- Date : {report.date:%Y-%m-%d %H:%M}",
        f"- Golden Dataset : `{report.golden}` ({report.n_questions} questions)",
        f"- Recherche : top-{report.top_k}, filtre `medicament` quand la question en a un",
        "- Pertinent = même `doc_id` et même `rubrique_num` qu'une rubrique attendue",
        f"- Objectif (fiche de cadrage) : Recall@5 ≥ {target}",
        "",
        "| Collection | Réglage (chunk-size / overlap) | Points | Recall@1 | Recall@3 | Recall@5 | MRR "
        f"| Temps moyen de recherche | Recall@5 ≥ {target} |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in report.results:
        lines.append(
            f"| {r.collection} | {r.setting} | {r.points} | {_pct(r.recall[1])} | {_pct(r.recall[3])} "
            f"| {_pct(r.recall[5])} | {r.mrr:.3f} | {r.avg_search_ms:.1f} ms | {_target(r)} |"
        )
    if report.missing:
        lines += ["", "Collections absentes de Qdrant (ignorées) : " + ", ".join(report.missing)]

    reference = next((r for r in report.results if r.collection == REFERENCE_COLLECTION), None)
    if reference is not None:
        lines += ["", f"## Questions ratées par {reference.collection} ({reference.setting})", ""]
        if not reference.missed:
            lines.append("Aucune : toutes les questions ont une rubrique attendue dans le top-5.")
        else:
            lines += [
                "Aucune rubrique attendue dans le top-5.",
                "",
                "| Id | Question | Attendu | Trouvé (top-3) |",
                "| --- | --- | --- | --- |",
            ]
            for q, found in reference.missed:
                expected = ", ".join(f"{d} {n}" for d, n in sorted(q.expected))
                lines.append(f"| {q.id} | {q.question} | {expected} | {', '.join(found) or '—'} |")
    return "\n".join(lines) + "\n"


def write_report(report: BenchmarkReport, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(to_markdown(report), encoding="utf-8")
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare les collections Qdrant (réglages de chunking) sur un Golden Dataset : "
            "Recall@1/3/5, MRR, temps de recherche."
        ),
        epilog=(
            "Format du Golden Dataset (JSONL, une question par ligne) : "
            '{"id": "q001", "question": "...", "medicament": "ibuprofene", '
            '"expected": [{"doc_id": "ibuprofene_rcp", "rubrique_num": "4.6"}], "reponse_attendue": "..."}. '
            "Pertinent = même doc_id et même rubrique_num qu'une entrée de expected."
        ),
    )
    parser.add_argument("--golden", default=DEFAULT_GOLDEN, help=f"Fichier JSONL (défaut : {DEFAULT_GOLDEN})")
    parser.add_argument(
        "--collections",
        default=",".join(DEFAULT_COLLECTIONS),
        type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
        help=f"Collections séparées par des virgules (défaut : {','.join(DEFAULT_COLLECTIONS)})",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Profondeur de recherche, >= 5 (défaut : 5)")
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT, help=f"Rapport Markdown (défaut : {DEFAULT_OUTPUT})"
    )
    args = parser.parse_args(argv)
    if args.top_k < max(RECALL_KS):
        parser.error(f"--top-k doit être >= {max(RECALL_KS)} (Recall@{max(RECALL_KS)})")
    if not args.collections:
        parser.error("--collections est vide")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    config.utf8_console()
    args = parse_args(argv)
    report = run(args)
    if not report.results:
        print("Aucune collection évaluée : rien n'est écrit.")
        return 1
    print(format_table(report))
    print(f"\nRapport écrit : {write_report(report, args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
