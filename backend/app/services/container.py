"""Services partagés par l'application, chargés UNE fois au démarrage (lifespan) et fermés à l'arrêt.

- moteur RAG : bge-m3, index BM25 (scroll Qdrant), cross-encoder (si activé), client LLM (Groq/Mistral) ;
- client Qdrant (synchrone, appelé via asyncio.to_thread) ;
- moteur SQLAlchemy async + fabrique de sessions ; création des tables du backend ;
- échauffement : un embedding bge-m3 (et une prédiction du reranker s'il est activé) sur une phrase
  factice, pour que la première vraie question ne paie pas l'initialisation de torch.

Les tests construisent un AppServices avec des faux composants et le passent à create_app().
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.services.rag_engine import RAGEngine

logger = logging.getLogger("dawalink")

WARMUP_TEXT = "Quelle est la posologie du paracétamol chez l'adulte ?"


@dataclass
class AppServices:
    settings: Settings
    rag: RAGEngine
    qdrant: Any = None  # QdrantClient (synchrone)
    db_engine: AsyncEngine | None = None
    sessionmaker: async_sessionmaker[AsyncSession] | None = None

    @property
    def collection(self) -> str:
        return self.settings.qdrant_collection_name

    @property
    def bm25_chunks(self) -> int | None:
        bm25 = getattr(self.rag.retriever, "bm25", None)
        return len(bm25) if bm25 is not None else None


def warm_up(rag: RAGEngine) -> dict[str, float]:
    """Premier calcul de bge-m3 (et du reranker) sur une phrase factice ; durées en ms.

    Fonction synchrone (calcul CPU), appelée via asyncio.to_thread.
    """
    timings: dict[str, float] = {}
    embedder = getattr(rag.retriever, "embedder", None)
    if embedder is not None:
        started = time.perf_counter()
        embedder.embed([WARMUP_TEXT])
        timings["embedding_ms"] = 1000 * (time.perf_counter() - started)
    model = getattr(rag.reranker, "model", None)
    if model is not None:
        started = time.perf_counter()
        model.predict([(WARMUP_TEXT, WARMUP_TEXT)], show_progress_bar=False)
        timings["reranker_ms"] = 1000 * (time.perf_counter() - started)
    return timings


async def warm_up_services(rag: RAGEngine) -> None:
    """Échauffement journalisé ; une erreur n'empêche pas le démarrage."""
    try:
        timings = await asyncio.to_thread(warm_up, rag)
    except Exception as exc:
        logger.warning("Échauffement des modèles impossible : %s: %s", type(exc).__name__, exc)
        return
    if timings:
        detail = ", ".join(f"{name} {ms:.0f} ms" for name, ms in timings.items())
        logger.info("Échauffement des modèles : %s", detail)


async def load_services(settings: Settings) -> AppServices:
    """Charge modèles, index et clients. Une erreur Qdrant ou modèle empêche le démarrage."""
    has_key = settings.llm_api_key is not None
    if not has_key:
        logger.warning("%s absente : /chat renverra une erreur de génération", settings.llm_key_env)
    logger.info(
        "Chargement de %s, reranker %s, index BM25 ; LLM %s (%s)…",
        settings.embedding_model_name,
        settings.reranker_model_name if settings.rerank_enabled else "désactivé",
        settings.llm_model,
        settings.llm_provider,
    )
    rag = await asyncio.to_thread(RAGEngine.from_settings, settings, has_key)
    await warm_up_services(rag)
    services = AppServices(settings=settings, rag=rag, qdrant=getattr(rag.retriever, "client", None))
    logger.info("BM25 : %s chunks de %s", services.bm25_chunks, settings.qdrant_collection_name)

    url = settings.async_database_url
    if url is None:
        logger.warning("DATABASE_URL absente : l'historique ne sera pas enregistré")
        return services
    from app.db.session import create_engine, create_sessionmaker, create_tables

    services.db_engine = create_engine(url)
    services.sessionmaker = create_sessionmaker(services.db_engine)
    if settings.db_create_tables:
        try:
            await create_tables(services.db_engine)
        except Exception as exc:  # base indisponible : le chat fonctionne, sans historique
            logger.warning("Création des tables impossible : %s: %s", type(exc).__name__, exc)
    return services


async def close_services(services: AppServices) -> None:
    """Fermeture propre : client LLM, client Qdrant, pool PostgreSQL."""
    llm_client = getattr(services.rag.llm, "client", None)
    if llm_client is not None and hasattr(llm_client, "__aexit__"):
        try:
            await llm_client.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning("Fermeture du client LLM : %s", exc)
    if services.qdrant is not None and hasattr(services.qdrant, "close"):
        try:
            await asyncio.to_thread(services.qdrant.close)
        except Exception as exc:
            logger.warning("Fermeture du client Qdrant : %s", exc)
    if services.db_engine is not None:
        await services.db_engine.dispose()
