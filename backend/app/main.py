"""Application FastAPI DawaLink.

Lancement (depuis la racine du dépôt) :
    uvicorn backend.app.main:app --reload
ou depuis backend/ (conteneur) :
    uvicorn app.main:app

Le lifespan charge UNE fois bge-m3, le reranker (si RERANK_ENABLED), l'index BM25, le client Qdrant,
le client LLM et le moteur SQLAlchemy, puis les ferme à l'arrêt. Swagger : /docs.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, conversations, pharmacies, system
from app.core.config import Settings, get_settings
from app.services.container import AppServices, close_services, load_services

logger = logging.getLogger("dawalink")

DESCRIPTION = """Assistant RAG pour pharmaciens : recherche hybride (bge-m3 + BM25, fusion RRF),
reranking cross-encoder optionnel, réponse citée par le LLM (Groq ou Mistral) en streaming SSE,
historique PostgreSQL, disponibilité en pharmacie.

**Ne remplace pas l'avis d'un professionnel de santé.**"""


def create_app(services: AppServices | None = None, settings: Settings | None = None) -> FastAPI:
    """services fourni (tests) : rien n'est chargé ni fermé par le lifespan."""
    settings = settings or (services.settings if services else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is not None:
            app.state.services = services
            yield
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
        loaded = await load_services(settings)
        app.state.services = loaded
        logger.info("DawaLink prêt (collection %s)", settings.qdrant_collection_name)
        try:
            yield
        finally:
            await close_services(loaded)
            logger.info("DawaLink arrêté proprement")

    app = FastAPI(
        title="DawaLink API", version=settings.app_version, description=DESCRIPTION, lifespan=lifespan
    )
    if services is not None:  # httpx.ASGITransport n'exécute pas le lifespan
        app.state.services = services
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    for module in (system, chat, conversations, pharmacies):
        app.include_router(module.router)
    return app


app = create_app()
