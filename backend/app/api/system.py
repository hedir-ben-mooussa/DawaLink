"""GET /health : état de Qdrant, de PostgreSQL et des modèles chargés."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text

from app.api.deps import get_services
from app.schemas import ComponentStatus, HealthDTO, ModelsStatus, QdrantStatus
from app.services.container import AppServices

router = APIRouter(tags=["système"])
CHECK_TIMEOUT_S = 5.0


async def qdrant_status(services: AppServices) -> QdrantStatus:
    try:
        count = await asyncio.wait_for(
            asyncio.to_thread(services.qdrant.count, services.collection, exact=True), CHECK_TIMEOUT_S
        )
        return QdrantStatus(ok=True, collection=services.collection, points=count.count)
    except Exception as exc:
        return QdrantStatus(
            ok=False, collection=services.collection, detail=f"{type(exc).__name__}: {exc}"[:200]
        )


async def postgres_status(services: AppServices) -> ComponentStatus:
    if services.db_engine is None:
        return ComponentStatus(ok=False, detail="DATABASE_URL absente")
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            async with services.db_engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        return ComponentStatus(ok=True)
    except Exception as exc:
        return ComponentStatus(ok=False, detail=f"{type(exc).__name__}: {exc}"[:200])


@router.get("/health", summary="État du service", response_model=HealthDTO)
async def health(services: Annotated[AppServices, Depends(get_services)]) -> HealthDTO:
    qdrant, postgres = await asyncio.gather(qdrant_status(services), postgres_status(services))
    s = services.settings
    models = ModelsStatus(
        embedding=s.embedding_model_name,
        reranker=s.reranker_model_name if services.rag.reranker is not None else None,
        bm25_chunks=services.bm25_chunks,
        llm=s.llm_model if services.rag.llm is not None else None,
    )
    ok = qdrant.ok and postgres.ok and models.llm is not None
    return HealthDTO(
        status="ok" if ok else "degraded",
        version=s.app_version,
        qdrant=qdrant,
        postgres=postgres,
        models=models,
    )
