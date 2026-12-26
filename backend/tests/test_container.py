import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from api_fakes import client_for, make_services
from fakes import FakeRetriever

import app.db.session as db_session_module
import app.main as main_module
from app.core.config import Settings
from app.main import create_app
from app.services import container
from app.services.container import close_services, load_services
from app.services.rag_engine import RAGEngine


async def test_close_services_closes_mistral_qdrant_and_db_pool(mistral_client):
    services = make_services()
    services.rag.llm = SimpleNamespace(client=mistral_client)
    services.qdrant = MagicMock()
    services.db_engine = MagicMock(dispose=AsyncMock())
    await close_services(services)
    mistral_client.__aexit__.assert_awaited_once()
    services.qdrant.close.assert_called_once()
    services.db_engine.dispose.assert_awaited_once()


async def test_close_services_tolerates_missing_components_and_errors(caplog):
    services = make_services(with_db=False)
    failing_client = MagicMock(__aexit__=AsyncMock(side_effect=RuntimeError("déjà fermé")))
    services.rag.llm = SimpleNamespace(client=failing_client)
    services.qdrant = MagicMock(close=MagicMock(side_effect=RuntimeError("déjà fermé")))
    with caplog.at_level(logging.WARNING, logger="dawalink"):
        await close_services(services)  # ne lève pas
    assert "Fermeture du client LLM" in caplog.text and "Fermeture du client Qdrant" in caplog.text


# --------------------------------------------------------------------------- chargement au démarrage


def fake_engine(settings, with_llm):
    """RAGEngine.from_settings simulé : aucun modèle chargé, retriever avec client Qdrant et BM25."""
    retriever = FakeRetriever([])
    retriever.client = "qdrant"
    retriever.bm25 = [1, 2, 3]
    fake_engine.calls.append(with_llm)
    return RAGEngine(retriever, None, object() if with_llm else None)


@pytest.fixture
def from_settings(monkeypatch):
    fake_engine.calls = []
    monkeypatch.setattr(RAGEngine, "from_settings", staticmethod(fake_engine))
    return fake_engine


async def test_load_services_without_key_and_without_database(from_settings, caplog):
    settings = Settings(_env_file=None, groq_api_key=None, database_url=None)
    with caplog.at_level(logging.WARNING, logger="dawalink"):
        services = await load_services(settings)
    assert from_settings.calls == [False]
    assert services.qdrant == "qdrant" and services.bm25_chunks == 3 and services.db_engine is None
    assert "GROQ_API_KEY absente" in caplog.text and "DATABASE_URL absente" in caplog.text


async def test_load_services_creates_engine_and_tables(from_settings, monkeypatch):
    engine = MagicMock(name="engine")
    create_tables = AsyncMock()
    monkeypatch.setattr(db_session_module, "create_engine", lambda url: engine)
    monkeypatch.setattr(db_session_module, "create_tables", create_tables)
    settings = Settings(_env_file=None, groq_api_key="k", database_url="postgresql://u:p@h/db")
    services = await load_services(settings)
    assert from_settings.calls == [True]
    assert services.db_engine is engine and services.sessionmaker is not None
    create_tables.assert_awaited_once_with(engine)


async def test_load_services_survives_table_creation_failure(from_settings, monkeypatch, caplog):
    monkeypatch.setattr(db_session_module, "create_engine", lambda url: MagicMock())
    monkeypatch.setattr(db_session_module, "create_tables", AsyncMock(side_effect=OSError("refusé")))
    settings = Settings(_env_file=None, groq_api_key="k", database_url="postgresql://u:p@h/db")
    with caplog.at_level(logging.WARNING, logger="dawalink"):
        services = await load_services(settings)
    assert services.sessionmaker is not None  # le chat fonctionne, sans historique
    assert "Création des tables impossible : OSError: refusé" in caplog.text


async def test_load_services_can_skip_table_creation(from_settings, monkeypatch):
    create_tables = AsyncMock()
    monkeypatch.setattr(db_session_module, "create_engine", lambda url: MagicMock())
    monkeypatch.setattr(db_session_module, "create_tables", create_tables)
    settings = Settings(
        _env_file=None, groq_api_key="k", database_url="postgresql://h/db", db_create_tables=False
    )
    await load_services(settings)
    create_tables.assert_not_awaited()


async def test_lifespan_loads_services_once_and_closes_them(monkeypatch):
    services = make_services()
    load = AsyncMock(return_value=services)
    close = AsyncMock()
    monkeypatch.setattr(main_module, "load_services", load)
    monkeypatch.setattr(main_module, "close_services", close)
    app = create_app(settings=Settings(_env_file=None))
    async with app.router.lifespan_context(app):
        assert app.state.services is services
        async with client_for(app) as client:
            assert (await client.get("/health")).status_code == 200
        close.assert_not_awaited()
    load.assert_awaited_once()
    close.assert_awaited_once_with(services)


async def test_lifespan_with_injected_services_loads_nothing(monkeypatch):
    load = AsyncMock()
    monkeypatch.setattr(main_module, "load_services", load)
    services = make_services()
    app = create_app(services)
    async with app.router.lifespan_context(app):
        assert app.state.services is services
    load.assert_not_awaited()


def test_container_module_exposes_services_dataclass():
    assert (
        container.AppServices(
            settings=Settings(_env_file=None), rag=RAGEngine(FakeRetriever([]), None)
        ).bm25_chunks
        is None
    )


# --------------------------------------------------------------------------- échauffement


class CountingEmbedder:
    def __init__(self, fail: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail

    def embed(self, texts):
        if self.fail is not None:
            raise self.fail
        self.calls.append(list(texts))
        return [[0.0, 1.0] for _ in texts]


def test_warm_up_embeds_and_predicts_with_reranker():
    from fakes import KeywordCrossEncoder

    from app.services.reranker import Reranker

    retriever = FakeRetriever([])
    retriever.embedder = CountingEmbedder()
    cross_encoder = KeywordCrossEncoder("posologie")
    timings = container.warm_up(RAGEngine(retriever, Reranker(cross_encoder), None))
    assert retriever.embedder.calls == [[container.WARMUP_TEXT]]
    assert cross_encoder.pairs == [(container.WARMUP_TEXT, container.WARMUP_TEXT)]
    assert set(timings) == {"embedding_ms", "reranker_ms"} and all(v >= 0 for v in timings.values())


def test_warm_up_without_reranker_nor_embedder():
    retriever = FakeRetriever([])
    retriever.embedder = CountingEmbedder()
    assert set(container.warm_up(RAGEngine(retriever, None, None))) == {"embedding_ms"}
    assert container.warm_up(RAGEngine(FakeRetriever([]), None, None)) == {}


async def test_load_services_warms_up_and_logs_duration(monkeypatch, caplog):
    embedder = CountingEmbedder()

    def engine_with_embedder(settings, with_llm):
        retriever = FakeRetriever([])
        retriever.client, retriever.bm25, retriever.embedder = "qdrant", [1], embedder
        return RAGEngine(retriever, None, None)

    monkeypatch.setattr(RAGEngine, "from_settings", staticmethod(engine_with_embedder))
    with caplog.at_level(logging.INFO, logger="dawalink"):
        await load_services(Settings(_env_file=None, database_url=None))
    assert embedder.calls == [[container.WARMUP_TEXT]]
    assert "Échauffement des modèles : embedding_ms" in caplog.text


async def test_warm_up_failure_does_not_prevent_startup(monkeypatch, caplog):
    def engine_failing(settings, with_llm):
        retriever = FakeRetriever([])
        retriever.client, retriever.bm25 = "qdrant", []
        retriever.embedder = CountingEmbedder(fail=RuntimeError("mémoire insuffisante"))
        return RAGEngine(retriever, None, None)

    monkeypatch.setattr(RAGEngine, "from_settings", staticmethod(engine_failing))
    with caplog.at_level(logging.WARNING, logger="dawalink"):
        services = await load_services(Settings(_env_file=None, database_url=None))
    assert services.rag is not None
    assert "Échauffement des modèles impossible : RuntimeError: mémoire insuffisante" in caplog.text
