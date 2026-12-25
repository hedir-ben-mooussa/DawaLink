"""Moteur RAG : recherche hybride → reranking → génération citée, avec les latences.

    engine = RAGEngine.from_settings(get_settings())
    result = engine.retrieve("L'ibuprofène pendant la grossesse ?", medicament="ibuprofene")
    answer = await engine.answer("...", medicament="ibuprofene")
    async for event in engine.stream_answer("..."):  # citations, puis tokens, puis done
        ...

Le retriever, le reranker et le LLM sont injectés : les tests les remplacent par des faux.
Sans extrait (ou si le meilleur score du reranker est sous rerank_min_score), le moteur répond
par le refus standard sans appeler le LLM.

answer() et stream_answer() ne bloquent pas la boucle asyncio : la recherche (embedding bge-m3,
Qdrant synchrone, BM25, cross-encoder) passe par asyncio.to_thread (atrace).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from app.models import Citation, Latencies, RAGAnswer, RetrievalResult, StreamEvent
from app.services.llm import REFUSAL, build_messages
from app.services.retrieval import Candidate, RetrievalOutput

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.core.config import Settings
    from app.services.reranker import RerankOutput


class Retriever(Protocol):
    def search(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalOutput: ...


class RerankerLike(Protocol):
    def rerank(self, question: str, candidates: Sequence[Candidate], top_k: int = 5) -> RerankOutput: ...


class LLM(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...

    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...


@dataclass
class RetrievalTrace:
    """Toutes les étapes d'une recherche : utile pour le POC et l'évaluation."""

    dense: list[Candidate]
    sparse: list[Candidate]
    fused: list[Candidate]
    reranked: list[Candidate]
    citations: list[Citation]
    latencies: Latencies
    timings_ms: dict[str, float] = field(default_factory=dict)


def _ms_since(started: float) -> float:
    return 1000 * (time.perf_counter() - started)


class RAGEngine:
    def __init__(
        self,
        retriever: Retriever,
        reranker: RerankerLike | None,
        llm: LLM | None = None,
        final_top_k: int = 5,
        rerank_min_score: float | None = None,
        rerank_candidates: int = 20,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.final_top_k = final_top_k
        self.rerank_candidates = rerank_candidates
        self.rerank_min_score = rerank_min_score

    @classmethod
    def from_settings(cls, settings: Settings, with_llm: bool = True) -> RAGEngine:
        """Charge les vrais composants : bge-m3, Qdrant + BM25, cross-encoder, client Mistral."""
        from qdrant_client import QdrantClient

        from app.services.embeddings import SentenceTransformerEmbedder
        from app.services.llm import MistralLLM, create_mistral_client
        from app.services.reranker import Reranker, load_cross_encoder
        from app.services.retrieval import HybridRetriever

        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_rest_port)
        retriever = HybridRetriever(
            client,
            settings.qdrant_collection_name,
            SentenceTransformerEmbedder(settings.embedding_model_name),
            dense_top_k=settings.dense_top_k,
            sparse_top_k=settings.sparse_top_k,
            rrf_k=settings.rrf_k,
        )
        reranker = Reranker(load_cross_encoder(settings.reranker_model_name))
        llm = None
        if with_llm:
            if settings.mistral_api_key is None or not settings.mistral_api_key.get_secret_value():
                raise RuntimeError("MISTRAL_API_KEY absente : définissez-la dans .env")
            llm = MistralLLM(
                create_mistral_client(settings.mistral_api_key.get_secret_value(), settings.llm_timeout_s),
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
        return cls(
            retriever,
            reranker,
            llm,
            settings.final_top_k,
            settings.rerank_min_score,
            settings.rerank_candidates,
        )

    # ------------------------------------------------------------------ recherche

    def trace(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalTrace:
        """Recherche hybride puis reranking des rerank_candidates premiers fusionnés (top-20 → top-5)."""
        output = self.retriever.search(question, medicament, category)
        latencies = Latencies(retrieval_ms=output.timings_ms.get("retrieval_ms", 0.0))
        if self.reranker is not None:
            pool = output.fused[: self.rerank_candidates]
            reranked = self.reranker.rerank(question, pool, self.final_top_k)
            top, latencies.rerank_ms = reranked.candidates, reranked.elapsed_ms
        else:
            top = output.fused[: self.final_top_k]
        citations = [Citation.from_candidate(i, c) for i, c in enumerate(top, start=1)]
        return RetrievalTrace(
            output.dense, output.sparse, output.fused, top, citations, latencies, dict(output.timings_ms)
        )

    def retrieve(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalResult:
        """Top-5 citations (après reranking) et latences de recherche."""
        started = time.perf_counter()
        trace = self.trace(question, medicament, category)
        trace.latencies.total_ms = _ms_since(started)
        return RetrievalResult(trace.citations, trace.latencies, fused_count=len(trace.fused))

    def should_refuse(self, citations: Sequence[Citation]) -> bool:
        if not citations:
            return True
        if self.rerank_min_score is None:
            return False
        best = max((c.rerank_score for c in citations if c.rerank_score is not None), default=None)
        return best is not None and best < self.rerank_min_score

    async def atrace(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalTrace:
        """trace() dans un thread : calculs CPU et appels Qdrant hors de la boucle asyncio."""
        return await asyncio.to_thread(self.trace, question, medicament, category)

    async def aretrieve(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalResult:
        return await asyncio.to_thread(self.retrieve, question, medicament, category)

    def _require_llm(self) -> LLM:
        if self.llm is None:
            raise RuntimeError("RAGEngine construit sans LLM : génération impossible")
        return self.llm

    # ------------------------------------------------------------------ génération

    async def answer(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RAGAnswer:
        """Réponse complète (un seul appel au LLM). ttft_ms = None dans ce mode."""
        started = time.perf_counter()
        trace = await self.atrace(question, medicament, category)
        latencies = trace.latencies
        if self.should_refuse(trace.citations):
            latencies.total_ms = _ms_since(started)
            return RAGAnswer(question, REFUSAL, trace.citations, latencies, refused=True)
        text = await self._require_llm().complete(build_messages(question, trace.citations))
        latencies.total_ms = _ms_since(started)
        return RAGAnswer(question, text.strip(), trace.citations, latencies, refused=REFUSAL in text)

    async def stream_answer(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> AsyncIterator[StreamEvent]:
        """Événements : citations (liste de Citation), token (str)…, done (RAGAnswer complète)."""
        started = time.perf_counter()
        trace = await self.atrace(question, medicament, category)
        latencies = trace.latencies
        yield StreamEvent("citations", trace.citations)

        if self.should_refuse(trace.citations):
            latencies.ttft_ms = _ms_since(started)
            yield StreamEvent("token", REFUSAL)
            latencies.total_ms = _ms_since(started)
            yield StreamEvent("done", RAGAnswer(question, REFUSAL, trace.citations, latencies, refused=True))
            return

        parts: list[str] = []
        # aclosing : si le consommateur s'arrête (client déconnecté), le stream LLM est fermé tout de suite.
        async with aclosing(self._require_llm().stream(build_messages(question, trace.citations))) as tokens:
            async for token in tokens:
                if latencies.ttft_ms is None:
                    latencies.ttft_ms = _ms_since(started)
                parts.append(token)
                yield StreamEvent("token", token)
        latencies.total_ms = _ms_since(started)
        text = "".join(parts).strip()
        yield StreamEvent(
            "done", RAGAnswer(question, text, trace.citations, latencies, refused=REFUSAL in text)
        )
