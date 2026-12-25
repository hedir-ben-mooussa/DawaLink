"""Objets échangés par le moteur RAG : citations, latences, réponse, événements de streaming."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.services.retrieval import Candidate


@dataclass
class Citation:
    """Un extrait envoyé au LLM, numéroté [index] dans le prompt et dans la réponse."""

    index: int
    chunk_id: str
    doc_id: str
    medicament: str
    category: str
    rubrique: str
    rubrique_num: str
    page: int | None
    content: str
    rerank_score: float | None = None
    rrf_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    source: str = ""  # nom du PDF d'origine

    @classmethod
    def from_candidate(cls, index: int, cand: Candidate) -> Citation:
        p = cand.payload
        page = p.get("page")
        return cls(
            index=index,
            chunk_id=str(p.get("chunk_id", cand.id)),
            doc_id=str(p.get("doc_id", "")),
            medicament=str(p.get("medicament", "")),
            category=str(p.get("category", "")),
            rubrique=str(p.get("rubrique", "")),
            rubrique_num=str(p.get("rubrique_num", "")),
            page=int(page) if page is not None else None,
            content=str(p.get("content", "")),
            rerank_score=cand.rerank_score,
            rrf_score=cand.rrf_score,
            dense_rank=cand.dense_rank,
            bm25_rank=cand.bm25_rank,
            source=str(p.get("source", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Latencies:
    """Latences en millisecondes. ttft et total sont comptés depuis le début de la requête."""

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    ttft_ms: float | None = None
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


@dataclass
class RetrievalResult:
    citations: list[Citation]
    latencies: Latencies
    fused_count: int = 0


@dataclass
class RAGAnswer:
    question: str
    answer: str
    citations: list[Citation]
    latencies: Latencies
    refused: bool = False

    @property
    def confidence(self) -> float | None:
        """Meilleur score du reranker parmi les citations (None sans reranker ni citation)."""
        scores = [c.rerank_score for c in self.citations if c.rerank_score is not None]
        return round(max(scores), 4) if scores else None


@dataclass
class StreamEvent:
    """Événement de stream_answer : citations d'abord, puis les tokens, puis done (latences)."""

    type: Literal["citations", "token", "done"]
    data: Any = field(default=None)
