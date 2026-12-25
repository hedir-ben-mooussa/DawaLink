"""POC du moteur RAG : dense seul, hybride RRF, après reranker, puis réponse générée et latences.

Affiche côte à côte les trois top-5 (doc_id, rubrique, page, score) pour montrer ce qu'apportent
BM25 et le reranker (activé ici pour la comparaison, --no-rerank pour l'ignorer), puis la réponse du
LLM (LLM_PROVIDER : Groq ou Mistral, en streaming) et les latences.

Exemples :
    python scripts/rag_hybrid_poc.py "Que risque un patient qui a avalé une grosse quantité de metformine ?" \
        --medicament metformine
    python scripts/rag_hybrid_poc.py --id q028          # question, filtre et rubriques attendues du golden
    python scripts/rag_hybrid_poc.py --id q021 --no-llm # recherche seule, sans appel au LLM
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import config  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.models import RAGAnswer  # noqa: E402
from app.services.rag_engine import RAGEngine, RetrievalTrace  # noqa: E402
from app.services.retrieval import Candidate  # noqa: E402
from benchmark_chunking import DEFAULT_GOLDEN, GoldenQuestion, is_relevant, load_golden  # noqa: E402

COLUMN_WIDTH = 44
TOP = 5


def describe(cand: Candidate, score: float | None, expected: frozenset | None) -> str:
    p = cand.payload
    mark = ""
    if expected is not None:
        mark = "✓ " if is_relevant(p, expected) else "  "
    score_txt = f"{score:.3f}" if score is not None else "  -  "
    return f"{mark}{p.get('doc_id')} {p.get('rubrique_num')} p.{p.get('page')} {score_txt}"


def side_by_side(trace: RetrievalTrace, expected: frozenset | None) -> list[str]:
    columns = {
        "Dense seul (cosine)": [describe(c, c.dense_score, expected) for c in trace.dense[:TOP]],
        "Hybride RRF (dense + BM25)": [describe(c, c.rrf_score, expected) for c in trace.fused[:TOP]],
        "Après reranker": [describe(c, c.rerank_score, expected) for c in trace.reranked[:TOP]],
    }
    lines = ["    " + "".join(f"{title:<{COLUMN_WIDTH}}" for title in columns)]
    for rank in range(TOP):
        cells = [col[rank] if rank < len(col) else "" for col in columns.values()]
        lines.append(f"{rank + 1:>2}. " + "".join(f"{cell:<{COLUMN_WIDTH}}" for cell in cells))
    return lines


def first_hit(cands: Sequence[Candidate], expected: frozenset) -> str:
    rank = next((i for i, c in enumerate(cands[:TOP], start=1) if is_relevant(c.payload, expected)), None)
    return f"rang {rank}" if rank else "absent du top-5"


async def generate(engine: RAGEngine, question: str, medicament: str | None) -> RAGAnswer:
    done: RAGAnswer | None = None
    async for event in engine.stream_answer(question, medicament):
        if event.type == "token":
            print(event.data, end="", flush=True)
        elif event.type == "done":
            done = event.data
    print()
    assert done is not None
    return done


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="POC RAG : dense vs RRF vs reranker, puis génération.")
    parser.add_argument("question", nargs="?", help="Question en langage naturel")
    parser.add_argument("--medicament", help="Filtre sur le médicament (ex. metformine)")
    parser.add_argument("--id", help=f"Question du golden ({DEFAULT_GOLDEN}), ex. q028")
    parser.add_argument("--golden", default=DEFAULT_GOLDEN, help=argparse.SUPPRESS)
    parser.add_argument("--collection", help="Collection Qdrant (défaut : QDRANT_COLLECTION_NAME du .env)")
    parser.add_argument("--no-llm", action="store_true", help="Recherche seule, sans appel au LLM")
    parser.add_argument("--no-rerank", action="store_true", help="Sans reranker (comme RERANK_ENABLED=false)")
    args = parser.parse_args(argv)
    if not args.question and not args.id:
        parser.error("donnez une question ou --id")
    return args


def main(argv: Sequence[str] | None = None, log: Callable[[str], None] = print) -> int:
    config.utf8_console()
    args = parse_args(argv)
    golden: GoldenQuestion | None = None
    if args.id:
        golden = next((q for q in load_golden(args.golden) if q.id == args.id), None)
        if golden is None:
            log(f"Question {args.id} absente de {args.golden}")
            return 1
    question: str = args.question or (golden.question if golden else "")
    medicament = args.medicament or (golden.medicament if golden else None)
    expected = golden.expected if golden else None

    settings = get_settings()
    if args.collection:
        settings = settings.model_copy(update={"qdrant_collection_name": args.collection})
    settings = settings.model_copy(update={"rerank_enabled": not args.no_rerank})
    log(f"Chargement : {settings.embedding_model_name}, {settings.reranker_model_name}, BM25 sur "
        f"{settings.qdrant_collection_name}…")  # fmt: skip
    engine = RAGEngine.from_settings(settings, with_llm=not args.no_llm)

    trace = engine.trace(question, medicament)
    log("")
    log(f"Question : {question}" + (f"  [{golden.id}]" if golden else ""))
    log(f"Filtre   : medicament={medicament or '-'} | collection {settings.qdrant_collection_name}")
    if expected:
        log("Attendu  : " + ", ".join(f"{d} {n}" for d, n in sorted(expected)) + "   (✓ = rubrique attendue)")
    log("")
    for line in side_by_side(trace, expected):
        log(line)
    if expected:
        log("")
        log(
            f"Première rubrique attendue : dense {first_hit(trace.dense, expected)} | "
            f"RRF {first_hit(trace.fused, expected)} | reranker {first_hit(trace.reranked, expected)}"
        )
    t = trace.timings_ms
    log("")
    log(
        f"Recherche : {trace.latencies.retrieval_ms:.0f} ms (embedding {t.get('embed_ms', 0):.0f}, "
        f"Qdrant {t.get('dense_ms', 0):.0f}, BM25 {t.get('bm25_ms', 0):.0f}) | "
        f"reranker : {trace.latencies.rerank_ms:.0f} ms sur "
        f"{min(len(trace.fused), engine.rerank_candidates)} candidats (fusion : {len(trace.fused)})"
    )
    if args.no_llm:
        return 0

    log("")
    log(f"Réponse ({settings.llm_provider} {settings.llm_model}) :")
    try:
        answer = asyncio.run(generate(engine, question, medicament))
    except Exception as exc:  # erreur de l'API du LLM (quota, clé, réseau) : message lisible
        log(f"\nERREUR génération : {type(exc).__name__}: {str(exc)[:300]}")
        return 2
    lat = answer.latencies
    log("")
    log(
        f"Latences : retrieval {lat.retrieval_ms:.0f} ms | rerank {lat.rerank_ms:.0f} ms | "
        f"TTFT {lat.ttft_ms or 0:.0f} ms | total {lat.total_ms:.0f} ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
