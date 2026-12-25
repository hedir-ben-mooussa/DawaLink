from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from api_fakes import make_services

from app.services.container import close_services


async def test_close_services_closes_mistral_qdrant_and_db_pool():
    services = make_services()
    llm_client = MagicMock()
    llm_client.__aexit__ = AsyncMock(return_value=False)
    services.rag.llm = SimpleNamespace(client=llm_client)
    services.qdrant = MagicMock()
    services.db_engine = MagicMock(dispose=AsyncMock())
    await close_services(services)
    llm_client.__aexit__.assert_awaited_once()
    services.qdrant.close.assert_called_once()
    services.db_engine.dispose.assert_awaited_once()


async def test_close_services_tolerates_missing_components_and_errors():
    services = make_services(with_db=False)
    services.rag.llm = None
    services.qdrant = MagicMock(close=MagicMock(side_effect=RuntimeError("déjà fermé")))
    await close_services(services)  # ne lève pas
