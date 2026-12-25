"""Moteur SQLAlchemy asynchrone, fabrique de sessions et dépendances FastAPI."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import Base


def create_engine(url: str) -> AsyncEngine:
    return create_async_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


def create_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_tables(engine: AsyncEngine) -> None:
    """Crée conversations, messages et citations s'ils n'existent pas (les autres tables sont ignorées)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


def get_sessionmaker(request: Request) -> async_sessionmaker[AsyncSession]:
    """Dépendance : fabrique de sessions (le streaming SSE ouvre sa propre session)."""
    maker: async_sessionmaker[AsyncSession] | None = getattr(request.app.state.services, "sessionmaker", None)
    if maker is None:
        raise HTTPException(status_code=503, detail="Base de données indisponible.")
    return maker


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Dépendance : une AsyncSession par requête, fermée à la fin."""
    async with get_sessionmaker(request)() as session:
        yield session
