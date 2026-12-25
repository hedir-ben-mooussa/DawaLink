"""Évaluation du moteur RAG sur le Golden Dataset : retrieval, génération, Ragas, latences.

1. Retrieval (30 questions, sans LLM) : Recall@1/3/5 et MRR pour trois modes :
   dense seul, hybride RRF (dense + BM25), hybride + reranker. Pertinent = même doc_id et même
   rubrique_num qu'une rubrique attendue (règle de benchmark_chunking).
2. Génération (LLM_PROVIDER / LLM_MODEL, en streaming) : réponse, contexts envoyés (top-5 du
   moteur, avec ou sans reranker selon RERANK_ENABLED), latences retrieval / rerank / TTFT / total.
3. Ragas (version 0.4, métriques « collections ») : juge RAGAS_JUDGE_MODEL du même fournisseur
   (endpoint compatible OpenAI) et bge-m3 pour les embeddings : faithfulness, answer_relevancy,
   context_precision, context_recall.

Quotas gratuits (Groq : requêtes/min, tokens/min, requêtes et tokens/jour, par modèle) :
- pause --pause entre les appels ; HTTP 429 « par minute » : nouvel essai, pauses croissantes ;
- HTTP 429 « par jour » : arrêt propre, les questions restantes sont listées ;
- chaque question (génération + Ragas) est ajoutée au fichier JSONL dès qu'elle est finie ;
  relancer la même commande reprend après la dernière question terminée (--start / --limit pour
  choisir la tranche, --no-resume pour tout refaire).

Résultats bruts : data/processed/evaluation_rag.json et evaluation_rag.jsonl (non suivis par git).

Exemples :
    python scripts/evaluate_rag.py --pause 20                  # tout, reprise automatique
    python scripts/evaluate_rag.py --start 10 --limit 5        # questions 11 à 15 du golden
    python scripts/evaluate_rag.py --skip-ragas                # retrieval + génération seulement
    python scripts/evaluate_rag.py --retrieval-only
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import statistics
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import config  # noqa: E402
from app.core.config import Settings, get_settings  # noqa: E402
from app.models import RAGAnswer  # noqa: E402
from app.services.rag_engine import RAGEngine, RetrievalTrace  # noqa: E402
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

T = TypeVar("T")

DEFAULT_OUTPUT = "data/processed/evaluation_rag.json"
MISTRAL_OPENAI_BASE_URL = "https://api.mistral.ai/v1"
DAILY_MARKERS = ("per day", "tokens per day", "requests per day", "(tpd)", "(rpd)")
MODES = ("dense", "hybrid_rrf", "hybrid_rerank")
MODE_LABELS = {"dense": "Dense seul", "hybrid_rrf": "Hybride RRF", "hybrid_rerank": "Hybride + reranker"}
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
TOP_K = 5


# --------------------------------------------------------------------------- retrieval (pur)


def mode_lists(trace: RetrievalTrace) -> dict[str, list[Candidate]]:
    return {
        "dense": trace.dense[:TOP_K],
        "hybrid_rrf": trace.fused[:TOP_K],
        "hybrid_rerank": trace.reranked[:TOP_K],
    }


def relevances(cands: Sequence[Candidate], expected: frozenset[tuple[str, str]]) -> list[bool]:
    return [is_relevant(c.payload, expected) for c in cands]


def first_rank(hits: Sequence[bool]) -> int | None:
    return next((rank for rank, hit in enumerate(hits, start=1) if hit), None)


def retrieval_metrics(per_question: Sequence[Sequence[bool]]) -> dict[str, float]:
    metrics = {f"recall@{k}": recall_at_k(per_question, k) for k in RECALL_KS}
    metrics["mrr"] = mrr(per_question)
    return metrics


def summarize(values: Sequence[float | None]) -> dict[str, float | None]:
    """Moyenne, médiane et P95 (méthode du rang le plus proche) ; None si aucune valeur."""
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return {"mean": None, "median": None, "p95": None, "n": 0}
    p95 = clean[min(len(clean) - 1, max(0, -(-95 * len(clean) // 100) - 1))]
    return {"mean": statistics.fmean(clean), "median": statistics.median(clean), "p95": p95, "n": len(clean)}


def rank_changes(rows: Sequence[dict]) -> dict[str, list[dict]]:
    """Questions dont le rang de la première rubrique attendue change entre RRF et reranker."""
    improved, degraded = [], []
    for row in rows:
        before, after = row["first_rank"]["hybrid_rrf"], row["first_rank"]["hybrid_rerank"]
        b, a = before or TOP_K + 1, after or TOP_K + 1
        if a < b:
            improved.append(row)
        elif a > b:
            degraded.append(row)
    return {"improved": improved, "degraded": degraded}


# --------------------------------------------------------------------------- quotas


def is_quota_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc).lower()
    return status == 429 or "429" in text or "rate limit" in text or "too many requests" in text


def is_daily_limit(exc: BaseException) -> bool:
    """429 dû au quota du JOUR (Groq : TPD / RPD) : inutile de réessayer avant demain."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:  # Ragas/instructor enveloppent l'erreur
        seen.add(id(current))
        text = str(current).lower()
        if is_quota_error(current) and any(marker in text for marker in DAILY_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


class DailyLimitError(RuntimeError):
    """Quota journalier du fournisseur atteint : l'évaluation s'arrête proprement."""


async def with_retries(
    call: Callable[[], Awaitable[T]],
    retries: int = 5,
    base_pause: float = 5.0,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    log: Callable[[str], None] = print,
) -> T:
    """Relance call() après une erreur de quota (pauses base, 2×base, 4×base…).

    Les autres erreurs, et la dernière erreur de quota, remontent.
    """
    for attempt in range(retries + 1):
        try:
            return await call()
        except Exception as exc:
            if is_daily_limit(exc):
                raise DailyLimitError(str(exc)[:300]) from exc
            if not is_quota_error(exc) or attempt == retries:
                raise
            pause = base_pause * 2**attempt
            log(f"    quota atteint ({type(exc).__name__}), pause {pause:.0f} s")
            await sleep(pause)
    raise AssertionError("inaccessible")


# --------------------------------------------------------------------------- Ragas


class EngineRagasEmbeddings:
    """Adaptateur : bge-m3 déjà chargé par le moteur → interface d'embeddings de Ragas 0.4."""

    def __new__(cls, embedder: Any) -> Any:
        from ragas.embeddings import BaseRagasEmbedding

        class _Adapter(BaseRagasEmbedding):
            def __init__(self) -> None:
                super().__init__()

            def embed_text(self, text: str, **kwargs: Any) -> list[float]:
                return embedder.embed([text])[0]

            async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
                return embedder.embed([text])[0]

            def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                return embedder.embed(texts)

            async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                return embedder.embed(texts)

        return _Adapter()


def judge_base_url(settings: Settings) -> str:
    return settings.groq_base_url if settings.llm_provider == "groq" else MISTRAL_OPENAI_BASE_URL


def build_ragas_metrics(settings: Settings, embedder: Any, judge_model: str) -> dict[str, Any]:
    """Juge Ragas : judge_model chez le fournisseur choisi, via son endpoint compatible OpenAI."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    key = settings.llm_api_key
    if key is None:
        raise RuntimeError(f"{settings.llm_key_env} absente")
    # max_retries=0 : les 429 sont gérés par with_retries (pauses, arrêt sur quota du jour).
    client = AsyncOpenAI(api_key=key, base_url=judge_base_url(settings), max_retries=0)
    options: dict[str, Any] = {"temperature": 0.0, "max_tokens": 4096}
    if "gpt-oss" in judge_model:
        options["reasoning_effort"] = "low"
    llm = llm_factory(judge_model, provider="openai", client=client, **options)
    embeddings = EngineRagasEmbeddings(embedder)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def ragas_scores(
    metrics: dict[str, Any], sample: dict, pause: float, log: Callable[[str], None]
) -> dict:
    inputs = {
        "faithfulness": {
            "user_input": sample["question"],
            "response": sample["answer"],
            "retrieved_contexts": sample["contexts"],
        },
        "answer_relevancy": {"user_input": sample["question"], "response": sample["answer"]},
        "context_precision": {
            "user_input": sample["question"],
            "reference": sample["ground_truth"],
            "retrieved_contexts": sample["contexts"],
        },
        "context_recall": {
            "user_input": sample["question"],
            "reference": sample["ground_truth"],
            "retrieved_contexts": sample["contexts"],
        },
    }
    scores: dict[str, float | None] = {}
    errors: dict[str, str] = {}
    for name, metric in metrics.items():
        try:
            result = await with_retries(functools.partial(metric.ascore, **inputs[name]), log=log)
            scores[name] = float(result.value)
        except DailyLimitError as exc:  # inutile d'appeler le juge pour les métriques suivantes
            scores[name] = None
            errors[name] = f"429 rate limit per day: {str(exc)[:200]}"
            log(f"    {name} : quota du jour atteint")
            break
        except Exception as exc:  # une métrique en échec ne bloque pas les autres
            scores[name] = None
            errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log(f"    {name} : ERREUR {errors[name]}")
        await asyncio.sleep(pause)
    return {"scores": scores, "errors": errors}


# --------------------------------------------------------------------------- exécution


@dataclass
class EvalConfig:
    limit: int | None = None
    pause: float = 1.0
    skip_generation: bool = False
    skip_ragas: bool = False
    judge_model: str | None = None
    start: int = 0
    jsonl: Path | None = None  # résultats question par question, pour la reprise
    resume: bool = True


@dataclass
class EvalReport:
    settings: dict
    n_questions: int
    retrieval: dict[str, dict[str, float]] = field(default_factory=dict)
    latencies: dict[str, dict] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    generation: list[dict] = field(default_factory=list)
    ragas: dict[str, dict] = field(default_factory=dict)
    changes: dict[str, list[str]] = field(default_factory=dict)
    stopped: str | None = None  # raison d'un arrêt anticipé (quota du jour)
    remaining: list[str] = field(default_factory=list)  # questions non traitées


def select_questions(
    questions: Sequence[GoldenQuestion], limit: int | None, start: int = 0
) -> list[GoldenQuestion]:
    """Tranche [start, start + limit) dans l'ordre du golden : reproductible, donc reprenable."""
    end = None if limit is None else start + limit
    return list(questions[start:end])


def load_jsonl(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path | None, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def is_complete(record: dict, with_ragas: bool) -> bool:
    """Question terminée : génération réussie et, si demandé, toutes les métriques Ragas notées."""
    if "error" in record:
        return False
    if not with_ragas:
        return True
    scores = record.get("ragas", {}).get("scores", {})
    return all(scores.get(name) is not None for name in RAGAS_METRICS)


def evaluate_retrieval(
    engine: RAGEngine, questions: Sequence[GoldenQuestion], log
) -> tuple[list[dict], dict]:
    engine.trace("échauffement", None)  # premier appel : chargement paresseux, exclu des mesures
    rows: list[dict[str, Any]] = []
    for q in questions:
        trace = engine.trace(q.question, q.medicament)
        lists = mode_lists(trace)
        hits = {mode: relevances(cands, q.expected) for mode, cands in lists.items()}
        rows.append(
            {
                "id": q.id,
                "question": q.question,
                "expected": sorted(f"{d} {n}" for d, n in q.expected),
                "hits": hits,
                "first_rank": {mode: first_rank(h) for mode, h in hits.items()},
                "top3": {
                    mode: [f"{c.payload.get('doc_id')} {c.payload.get('rubrique_num')}" for c in cands[:3]]
                    for mode, cands in lists.items()
                },
                "retrieval_ms": trace.latencies.retrieval_ms,
                "rerank_ms": trace.latencies.rerank_ms,
                "timings_ms": trace.timings_ms,
            }
        )
        fr = rows[-1]["first_rank"]
        log(f"  {q.id} dense={fr['dense']} rrf={fr['hybrid_rrf']} rerank={fr['hybrid_rerank']}")
    metrics = {mode: retrieval_metrics([row["hits"][mode] for row in rows]) for mode in MODES}
    return rows, metrics


async def generate_one(engine: RAGEngine, q: GoldenQuestion, log: Callable[[str], None]) -> dict:
    """Réponse en streaming (avec relances sur quota) ; erreur notée dans le résultat."""

    async def run() -> RAGAnswer:
        done: RAGAnswer | None = None
        async for event in engine.stream_answer(q.question, q.medicament):
            if event.type == "done":
                done = event.data
        assert done is not None
        return done

    try:
        answer = await with_retries(run, log=log)
    except DailyLimitError:
        raise
    except Exception as exc:
        log(f"  {q.id} génération : ERREUR {type(exc).__name__}: {str(exc)[:200]}")
        return {"id": q.id, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    lat = answer.latencies
    log(f"  {q.id} TTFT {lat.ttft_ms or 0:.0f} ms, total {lat.total_ms:.0f} ms")
    return {
        "id": q.id,
        "question": q.question,
        "ground_truth": q.reponse_attendue,
        "answer": answer.answer,
        "refused": answer.refused,
        "contexts": [c.content for c in answer.citations],
        "citations": [f"[{c.index}] {c.doc_id} {c.rubrique_num} p.{c.page}" for c in answer.citations],
        "latencies": lat.to_dict(),
    }


async def generate_and_judge(
    engine: RAGEngine,
    settings: Settings,
    questions: Sequence[GoldenQuestion],
    cfg: EvalConfig,
    report: EvalReport,
    log: Callable[[str], None],
) -> None:
    """Question par question : génération, Ragas, puis ajout au JSONL. Reprise sur le JSONL."""
    with_ragas = not cfg.skip_ragas
    judge = cfg.judge_model or settings.ragas_judge_model
    previous = {r["id"]: r for r in load_jsonl(cfg.jsonl)} if cfg.resume else {}
    selected = select_questions(questions, cfg.limit, cfg.start)
    todo = [q for q in selected if not (q.id in previous and is_complete(previous[q.id], with_ragas))]
    log(
        f"Génération : {len(todo)} questions à traiter sur {len(selected)} "
        f"({len(selected) - len(todo)} déjà faites) ; {settings.llm_provider} {settings.llm_model}"
        + (f", juge {judge}" if with_ragas else "")
    )
    metrics: dict[str, Any] | None = None
    results = {qid: r for qid, r in previous.items() if qid in {q.id for q in selected}}
    for position, q in enumerate(todo):
        try:
            sample = await generate_one(engine, q, log)
            if with_ragas and "error" not in sample:
                if metrics is None:
                    embedder = getattr(engine.retriever, "embedder", None)
                    if embedder is None:
                        raise RuntimeError(
                            "Ragas : le retriever du moteur n'expose pas de modèle d'embeddings"
                        )
                    metrics = build_ragas_metrics(settings, embedder, judge)
                await asyncio.sleep(cfg.pause)
                sample["ragas"] = await ragas_scores(metrics, sample, cfg.pause, log)
                if any(is_daily_limit_text(e) for e in sample["ragas"]["errors"].values()):
                    raise DailyLimitError("quota journalier du juge atteint")
        except DailyLimitError as exc:
            report.stopped = str(exc)[:300]
            report.remaining = [x.id for x in todo[position:]]
            log(f"  ARRÊT : quota du jour atteint, {len(report.remaining)} questions restantes")
            break
        results[q.id] = sample
        append_jsonl(cfg.jsonl, sample)
        await asyncio.sleep(cfg.pause)
    report.generation = [results[q.id] for q in selected if q.id in results]


def is_daily_limit_text(message: str) -> bool:
    text = message.lower()
    return ("429" in text or "rate limit" in text) and any(marker in text for marker in DAILY_MARKERS)


async def evaluate(engine: RAGEngine, settings: Settings, questions: Sequence[GoldenQuestion],
                   cfg: EvalConfig, log: Callable[[str], None] = print) -> EvalReport:  # fmt: skip
    report = EvalReport(
        settings={
            "collection": settings.qdrant_collection_name,
            "embedding": settings.embedding_model_name,
            "reranker": settings.reranker_model_name,
            "rerank_enabled": engine.reranker is not None,
            "llm_provider": settings.llm_provider,
            "llm": settings.llm_model,
            "reasoning_effort": settings.llm_reasoning_effort,
            "judge": cfg.judge_model or settings.ragas_judge_model,
            "dense_top_k": settings.dense_top_k,
            "sparse_top_k": settings.sparse_top_k,
            "rrf_k": settings.rrf_k,
            "final_top_k": settings.final_top_k,
        },
        n_questions=len(questions),
    )
    log(f"Retrieval : {len(questions)} questions")
    report.rows, report.retrieval = evaluate_retrieval(engine, questions, log)
    changes = rank_changes(report.rows)
    report.changes = {kind: [row["id"] for row in rows] for kind, rows in changes.items()}
    report.latencies = {
        "retrieval_ms": summarize([r["retrieval_ms"] for r in report.rows]),
        "rerank_ms": summarize([r["rerank_ms"] for r in report.rows]),
        "embed_ms": summarize([r["timings_ms"].get("embed_ms") for r in report.rows]),
        "qdrant_ms": summarize([r["timings_ms"].get("dense_ms") for r in report.rows]),
        "bm25_ms": summarize([r["timings_ms"].get("bm25_ms") for r in report.rows]),
    }
    if cfg.skip_generation:
        return report

    await generate_and_judge(engine, settings, questions, cfg, report, log)
    ok = [s for s in report.generation if "error" not in s]
    for key in ("ttft_ms", "total_ms"):
        report.latencies[f"e2e_{key}"] = summarize([s["latencies"][key] for s in ok])
    judged = [s for s in ok if "ragas" in s]
    if judged:
        report.ragas = {
            name: summarize([s["ragas"]["scores"].get(name) for s in judged]) for name in RAGAS_METRICS
        }
    return report


# --------------------------------------------------------------------------- sorties


def fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def format_tables(report: EvalReport) -> str:
    lines = [
        f"Retrieval ({report.n_questions} questions, top-{TOP_K})",
        "",
        "| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in MODES:
        m = report.retrieval[mode]
        recalls = " | ".join(f"{m[f'recall@{k}']:.1%}" for k in RECALL_KS)
        lines.append(f"| {MODE_LABELS[mode]} | {recalls} | {m['mrr']:.3f} |")
    lines += [
        "",
        "Latences (ms)",
        "",
        "| Étape | Moyenne | Médiane | P95 | n |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, s in report.latencies.items():
        lines.append(
            f"| {key} | {fmt(s['mean'], 0)} | {fmt(s['median'], 0)} | {fmt(s['p95'], 0)} | {s['n']} |"
        )
    if report.ragas:
        lines += ["", "Ragas", "", "| Métrique | Moyenne | Médiane | n |", "| --- | ---: | ---: | ---: |"]
        for name, s in report.ragas.items():
            lines.append(f"| {name} | {fmt(s['mean'])} | {fmt(s['median'])} | {s['n']} |")
    if report.stopped:
        lines += ["", f"Arrêt anticipé (quota du jour) : {len(report.remaining)} questions restantes "
                  f"{report.remaining}"]  # fmt: skip
    lines += ["", f"Reranker vs RRF : améliorées {report.changes.get('improved')}, "
              f"dégradées {report.changes.get('degraded')}"]  # fmt: skip
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluation du moteur RAG : retrieval, génération, Ragas.")
    parser.add_argument("--golden", default=DEFAULT_GOLDEN, help=f"JSONL (défaut : {DEFAULT_GOLDEN})")
    parser.add_argument(
        "--start", type=int, default=0, help="Génération et Ragas à partir de la question n° start+1"
    )
    parser.add_argument(
        "--limit", type=int, help="Nombre de questions pour génération et Ragas (défaut : toutes)"
    )
    parser.add_argument("--pause", type=float, default=1.0, help="Pause entre appels LLM, en s (défaut : 1)")
    parser.add_argument("--judge-model", help="Modèle juge Ragas (défaut : RAGAS_JUDGE_MODEL)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore les résultats déjà dans le JSONL")
    parser.add_argument("--collection", help="Collection Qdrant (défaut : QDRANT_COLLECTION_NAME)")
    parser.add_argument("--skip-ragas", action="store_true", help="Sans Ragas")
    parser.add_argument("--retrieval-only", action="store_true", help="Retrieval seul, sans appel au LLM")
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT, help=f"Résultats JSON (défaut : {DEFAULT_OUTPUT})"
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être >= 1")
    if args.start < 0:
        parser.error("--start doit être >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    config.utf8_console()
    args = parse_args(argv)
    settings = get_settings()
    if args.collection:
        settings = settings.model_copy(update={"qdrant_collection_name": args.collection})
    questions = load_golden(args.golden)
    started = time.perf_counter()
    engine = RAGEngine.from_settings(settings, with_llm=not args.retrieval_only)
    output = Path(args.output)
    cfg = EvalConfig(
        limit=args.limit,
        pause=args.pause,
        skip_generation=args.retrieval_only,
        skip_ragas=args.skip_ragas or args.retrieval_only,
        judge_model=args.judge_model,
        start=args.start,
        jsonl=output.with_suffix(".jsonl"),
        resume=not args.no_resume,
    )
    report = asyncio.run(evaluate(engine, settings, questions, cfg))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(format_tables(report))
    print(f"\nRésultats : {output} et {cfg.jsonl} ({time.perf_counter() - started:.0f} s)")
    return 3 if report.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
