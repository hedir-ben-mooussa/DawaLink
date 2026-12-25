"""Moteur RAG à faux composants pour tester les scripts d'évaluation et le POC sans modèle ni réseau.

Le vrai RAGEngine du backend est utilisé ; seuls le retriever, le cross-encoder et le LLM sont simulés.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from app.core.config import Settings
from app.services.rag_engine import RAGEngine
from app.services.reranker import Reranker
from app.services.retrieval import Candidate, RetrievalOutput, fuse_candidates


def chunk(doc_id: str, num: str, content: str, page: int = 1) -> dict:
    medicament, category = doc_id.split("_")
    return {
        "doc_id": doc_id,
        "medicament": medicament,
        "category": category,
        "rubrique": f"{num} Rubrique",
        "rubrique_num": num,
        "page": page,
        "content": content,
        "chunk_id": f"{doc_id}_{num}",
    }


class StaticRetriever:
    """Dense : 4.4 puis 4.9 ; BM25 : 4.9 seul. La fusion RRF met donc 4.9 en tête."""

    def __init__(self) -> None:
        self.embedder = "bge-m3 simulé"

    def search(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalOutput:
        a = Candidate(
            "a", chunk("metformine_rcp", "4.4", "acidose lactique, mises en garde", 5), dense_rank=1
        )
        b = Candidate("b", chunk("metformine_rcp", "4.9", "surdosage : hémodialyse", 10), dense_rank=2)
        b_sparse = Candidate("b", b.payload, bm25_rank=1, bm25_score=3.0)
        return RetrievalOutput(
            dense=[a, b],
            sparse=[b_sparse],
            fused=fuse_candidates([a, b], [b_sparse]),
            timings_ms={"retrieval_ms": 12.0, "embed_ms": 5.0, "dense_ms": 4.0, "bm25_ms": 1.0},
        )


class KeywordModel:
    """Cross-encoder simulé : 1 si le passage contient « surdosage », 0 sinon."""

    def predict(self, sentences: Sequence[tuple[str, str]], **kwargs: object) -> list[float]:
        return [1.0 if "surdosage" in passage else 0.0 for _, passage in sentences]


class StreamingLLM:
    def __init__(
        self, tokens: Sequence[str] = ("Hémodialyse ", "[1]."), fail: Exception | None = None
    ) -> None:
        self.tokens, self.fail = list(tokens), fail

    async def complete(self, messages: list[dict[str, str]]) -> str:
        return "".join(self.tokens)

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        if self.fail is not None:
            raise self.fail
        for token in self.tokens:
            yield token


def fake_engine(llm: StreamingLLM | None = None) -> RAGEngine:
    return RAGEngine(StaticRetriever(), Reranker(KeywordModel()), llm or StreamingLLM(), final_top_k=5)


def make_settings() -> Settings:
    return Settings(_env_file=None, mistral_api_key="clé-de-test", qdrant_collection_name="test_collection")


def write_golden(path: Path) -> Path:
    rows = [
        {
            "id": "q001",
            "question": "Que risque un patient en surdosage de metformine ?",
            "medicament": "metformine",
            "expected": [{"doc_id": "metformine_rcp", "rubrique_num": "4.9"}],
            "reponse_attendue": "Acidose.",
        },
        {
            "id": "q002",
            "question": "Mises en garde de la metformine ?",
            "medicament": "metformine",
            "expected": [{"doc_id": "metformine_rcp", "rubrique_num": "4.4"}],
            "reponse_attendue": "Rein.",
        },
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path
