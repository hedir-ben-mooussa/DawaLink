"""Fixtures communes des tests du backend : faux services, client HTTP, garde-fou réseau.

- Aucun test n'ouvre de connexion réseau vers l'extérieur (no_external_network, automatique).
  Les connexions locales restent permises : la boucle asyncio de Windows utilise une paire de
  sockets sur 127.0.0.1. Tout le reste (API Mistral, Hugging Face…) lève une erreur.
- Les composants lourds ou distants sont simulés (voir fakes.py et api_fakes.py) :
  Qdrant (MagicMock : client synchrone), client Mistral (AsyncMock : API asynchrone),
  cross-encoder et embedder (MagicMock qui enveloppent un faux déterministe),
  session SQLAlchemy (AsyncMock pour execute, commit, flush, get).
- `client` : httpx.AsyncClient relié à l'application par ASGITransport. create_app(services)
  remplace le lifespan : rien n'est chargé (ni bge-m3, ni reranker, ni Qdrant, ni PostgreSQL).
"""

import socket
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import httpx
import pytest
from api_fakes import client_for, make_services, mock_session, qdrant_mock
from fakes import FakeEmbedder, KeywordCrossEncoder, mistral_client_mock
from fastapi import FastAPI

from app.main import create_app
from app.services.container import AppServices

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    original_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOCAL_HOSTS:
            raise RuntimeError(f"Accès réseau interdit pendant les tests : {address!r}")
        return original_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


@pytest.fixture
def qdrant() -> MagicMock:
    return qdrant_mock()


@pytest.fixture
def mistral_client() -> MagicMock:
    return mistral_client_mock()


@pytest.fixture
def cross_encoder() -> MagicMock:
    """Reranker : score = nombre de « grossesse » dans le passage ; predict() est espionnable."""
    return MagicMock(wraps=KeywordCrossEncoder("grossesse"))


@pytest.fixture
def embedder() -> MagicMock:
    return MagicMock(wraps=FakeEmbedder())


@pytest.fixture
def db_session() -> MagicMock:
    return mock_session()


@pytest.fixture
def services(qdrant: MagicMock) -> AppServices:
    """Services complets à faux composants (moteur RAG, Qdrant, base et sessions simulés)."""
    return make_services(qdrant=qdrant)


@pytest.fixture
def app(services: AppServices) -> FastAPI:
    return create_app(services)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with client_for(app) as http:
        yield http
