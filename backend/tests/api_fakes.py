"""Faux services pour tester l'API : moteur RAG à faux composants, Qdrant, base et sessions simulés."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fakes import FakeLLM, FakeRetriever, KeywordCrossEncoder, payload

from app.core.config import Settings
from app.services.container import AppServices
from app.services.rag_engine import RAGEngine
from app.services.reranker import Reranker
from app.services.retrieval import Candidate


def candidates() -> list[Candidate]:
    p1 = payload(
        "ibuprofene_rcp", "4.6 Fertilité, grossesse et allaitement", "grossesse : contre-indiqué", 12
    )
    p1["source"] = "ibuprofene_rcp.pdf"
    p2 = payload("ibuprofene_notice", "2 Avant de prendre", "Grossesse : ne pas prendre au 3e trimestre", 7)
    p2["source"] = "ibuprofene_notice.pdf"
    return [Candidate("a", p1, rrf_score=0.03), Candidate("b", p2, rrf_score=0.02)]


class FailingLLM(FakeLLM):
    """Le premier appel lève une erreur HTTP (comme le SDK Mistral)."""

    def __init__(self, status_code: int = 402) -> None:
        super().__init__()
        self.status_code = status_code

    def _error(self) -> Exception:
        exc = Exception(f"API error occurred: Status {self.status_code}")
        exc.status_code = self.status_code  # type: ignore[attr-defined]
        return exc

    async def complete(self, messages):
        raise self._error()

    async def stream(self, messages):
        raise self._error()
        yield  # pragma: no cover


class SlowLLM(FakeLLM):
    """Émet un token puis attend : sert à simuler un client qui se déconnecte en cours de génération."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = False
        self.first_token = asyncio.Event()

    async def stream(self, messages):
        try:
            yield "Début"
            self.first_token.set()
            await asyncio.sleep(30)
            yield "jamais envoyé"
        finally:
            self.closed = True


class FakeQdrant:
    def __init__(self, points: int = 357, fail: bool = False) -> None:
        self.points, self.fail = points, fail

    def count(self, collection, exact=True):
        if self.fail:
            raise ConnectionError("Qdrant injoignable")
        return SimpleNamespace(count=self.points)


class FakeDBEngine:
    """Moteur SQLAlchemy simulé : connect() → conn.execute(SELECT 1)."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def connect(self):
        engine = self

        class _Conn:
            async def __aenter__(self):
                if engine.fail:
                    raise OSError("PostgreSQL injoignable")
                return SimpleNamespace(execute=AsyncMock())

            async def __aexit__(self, *exc):
                return False

        return _Conn()


def mock_session() -> MagicMock:
    """AsyncSession simulée : add() garde les objets, get() ne trouve rien, commit/flush/execute async."""
    session = MagicMock()
    session.added = []
    session.add.side_effect = session.added.append
    session.get = AsyncMock(return_value=None)
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.execute = AsyncMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    return session


def make_services(llm=None, *, with_db=True, qdrant=None, db_engine=None, rag_candidates=None) -> AppServices:
    settings = Settings(_env_file=None, mistral_api_key="test", qdrant_collection_name="test_collection")
    rag = RAGEngine(
        FakeRetriever(candidates() if rag_candidates is None else rag_candidates),
        Reranker(KeywordCrossEncoder("grossesse")),
        llm
        if llm is not None
        else FakeLLM(text="Contre-indiqué au 3e trimestre [1].", tokens=("Contre-", "indiqué [1].")),
        final_top_k=5,
    )
    services = AppServices(settings=settings, rag=rag, qdrant=qdrant or FakeQdrant())
    if with_db:
        session = mock_session()
        services.sessionmaker = MagicMock(return_value=session)
        services.session = session  # type: ignore[attr-defined]
        services.db_engine = db_engine or FakeDBEngine()
    return services
