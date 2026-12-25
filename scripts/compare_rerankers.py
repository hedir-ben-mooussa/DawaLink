"""Comparaison des rerankers sur le Golden Dataset : hybride RRF seul, puis + chaque cross-encoder.

Pour chaque question, la recherche hybride (bge-m3 + BM25, fusion RRF) est faite UNE fois ; chaque
reranker note ensuite les mêmes `--candidates` premiers candidats fusionnés et garde le top-5.
Mesures : Recall@1/3/5, MRR (pertinent = même doc_id et rubrique_num qu'une rubrique attendue) et
latence du rerank sur CPU (premier appel d'échauffement exclu).

Résultats bruts : data/processed/compare_rerankers.json (non suivi par git).

    python scripts/compare_rerankers.py
    python scripts/compare_rerankers.py --models none BAAI/bge-reranker-base --limit 5
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import config  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services.rag_engine import build_retriever  # noqa: E402
from app.services.reranker import Reranker, load_cross_encoder  # noqa: E402
from app.services.retrieval import Candidate  # noqa: E402
from benchmark_chunking import (  # noqa: E402
    DEFAULT_GOLDEN,
    RECALL_KS,
    GoldenQuestion,
    is_relevant,
    load_golden,
    mrr,
    recall_at_k,
)

DEFAULT_OUTPUT = "data/processed/compare_rerankers.json"
DEFAULT_MODELS = ("none", "BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3")
NONE = "none"
TOP_K = 5


def first_rank(hits: Sequence[bool]) -> int | None:
    return next((rank for rank, hit in enumerate(hits, start=1) if hit), None)


def score_lists(per_question: Sequence[Sequence[bool]]) -> dict[str, float]:
    metrics = {f"recall@{k}": recall_at_k(per_question, k) for k in RECALL_KS}
    metrics["mrr"] = mrr(per_question)
    return metrics


def run_model(
    name: str,
    questions: Sequence[GoldenQuestion],
    fused: dict[str, list[Candidate]],
    reranker: Reranker | None,
    candidates: int,
) -> dict[str, Any]:
    """Top-5 de chaque question pour un reranker (None : ordre RRF), métriques et latences."""
    if reranker is not None and questions:  # échauffement, exclu des mesures
        first = questions[0]
        reranker.rerank(first.question, [dataclasses.replace(c) for c in fused[first.id][:candidates]], TOP_K)
    hits: list[list[bool]] = []
    per_question: dict[str, Any] = {}
    latencies: list[float] = []
    for q in questions:
        pool = [dataclasses.replace(c) for c in fused[q.id][:candidates]]
        if reranker is None:
            top, elapsed = pool[:TOP_K], 0.0
        else:
            out = reranker.rerank(q.question, pool, TOP_K)
            top, elapsed = out.candidates, out.elapsed_ms
            latencies.append(elapsed)
        row = [is_relevant(c.payload, q.expected) for c in top]
        hits.append(row)
        per_question[q.id] = {"first_rank": first_rank(row), "rerank_ms": elapsed}
    metrics = score_lists(hits)
    metrics["rerank_ms_mean"] = sum(latencies) / len(latencies) if latencies else 0.0
    return {"model": name, "metrics": metrics, "questions": per_question}


def rank_changes(base: dict[str, Any], other: dict[str, Any]) -> dict[str, list[str]]:
    """Questions dont la première rubrique attendue monte ou descend par rapport à `base`."""
    improved, degraded = [], []
    for qid, row in other["questions"].items():
        before = base["questions"][qid]["first_rank"] or TOP_K + 1
        after = row["first_rank"] or TOP_K + 1
        if after < before:
            improved.append(qid)
        elif after > before:
            degraded.append(qid)
    return {"improved": improved, "degraded": degraded}


def format_table(results: Sequence[dict[str, Any]], n_questions: int) -> str:
    lines = [
        f"Rerankers ({n_questions} questions, top-{TOP_K})",
        "",
        "| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | Rerank moyen (ms, CPU) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    base = results[0]
    for res in results:
        m = res["metrics"]
        label = "Hybride RRF (sans reranker)" if res["model"] == NONE else f"+ {res['model']}"
        latency = "—" if res["model"] == NONE else f"{m['rerank_ms_mean']:.0f}"
        lines.append(
            f"| {label} | {m['recall@1']:.1%} | {m['recall@3']:.1%} | {m['recall@5']:.1%} "
            f"| {m['mrr']:.3f} | {latency} |"
        )
    for res in results[1:]:
        ch = rank_changes(base, res)
        lines.append(f"\n{res['model']} vs hybride : améliorées {ch['improved']}, dégradées {ch['degraded']}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare l'hybride RRF seul et avec plusieurs rerankers.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                        help="'none' (sans reranker) et/ou noms de cross-encoders Hugging Face")  # fmt: skip
    parser.add_argument("--golden", default=DEFAULT_GOLDEN, help=f"JSONL (défaut : {DEFAULT_GOLDEN})")
    parser.add_argument("--collection", help="Collection Qdrant (défaut : QDRANT_COLLECTION_NAME)")
    parser.add_argument("--candidates", type=int, help="Candidats notés (défaut : RERANK_CANDIDATES)")
    parser.add_argument("--limit", type=int, help="Seulement les N premières questions")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"JSON (défaut : {DEFAULT_OUTPUT})")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    retriever_factory: Callable[[Any], Any] = build_retriever,
    loader: Callable[[str], Any] = load_cross_encoder,
    log: Callable[[str], None] = print,
) -> int:
    config.utf8_console()
    args = parse_args(argv)
    settings = get_settings()
    if args.collection:
        settings = settings.model_copy(update={"qdrant_collection_name": args.collection})
    candidates = args.candidates or settings.rerank_candidates
    questions = load_golden(args.golden)[: args.limit]
    started = time.perf_counter()
    retriever = retriever_factory(settings)
    fused = {q.id: retriever.search(q.question, q.medicament).fused for q in questions}
    log(f"Recherche hybride : {len(questions)} questions, {settings.qdrant_collection_name}")
    results = []
    for name in args.models:
        log(f"  {name}…")
        reranker = None if name == NONE else Reranker(loader(name))
        results.append(run_model(name, questions, fused, reranker, candidates))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"collection": settings.qdrant_collection_name, "candidates": candidates, "results": results}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log("")
    log(format_table(results, len(questions)))
    log(f"\nRésultats : {output} ({time.perf_counter() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
