"""Dépendances communes des routes."""

from __future__ import annotations

from fastapi import HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.services.container import AppServices


def get_services(request: Request) -> AppServices:
    services: AppServices | None = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status_code=503, detail="Service en cours de démarrage.")
    return services


def get_optional_sessionmaker(request: Request) -> async_sessionmaker[AsyncSession] | None:
    """Fabrique de sessions, ou None sans base : le chat fonctionne alors sans historique."""
    services: AppServices | None = getattr(request.app.state, "services", None)
    return services.sessionmaker if services is not None else None
