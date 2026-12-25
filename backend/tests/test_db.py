"""Couche base de données sans PostgreSQL : moteur, sessions, création des tables, repository."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.db import repository
from app.db.models import Base, Conversation, Message
from app.db.session import create_engine, create_sessionmaker, create_tables, get_session, get_sessionmaker
from app.models import Citation, Latencies, RAGAnswer


async def test_engine_and_sessionmaker_do_not_connect():
    engine = create_engine("postgresql+asyncpg://u:p@db.invalid:5432/dawalink")  # aucune connexion ici
    try:
        assert engine.url.drivername == "postgresql+asyncpg"
        assert engine.pool.size() == 5
        maker = create_sessionmaker(engine)
        assert maker.kw["expire_on_commit"] is False
    finally:
        await engine.dispose()


async def test_create_tables_runs_create_all_in_a_transaction():
    conn = MagicMock(run_sync=AsyncMock())
    begin = MagicMock(__aenter__=AsyncMock(return_value=conn), __aexit__=AsyncMock(return_value=False))
    engine = MagicMock(begin=MagicMock(return_value=begin))
    await create_tables(engine)
    conn.run_sync.assert_awaited_once_with(Base.metadata.create_all)


def _request(sessionmaker):
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=SimpleNamespace(sessionmaker=sessionmaker)))
    )


async def test_get_session_yields_one_session_per_request(db_session):
    maker = MagicMock(return_value=db_session)
    sessions = [s async for s in get_session(_request(maker))]
    assert sessions == [db_session]
    db_session.__aexit__.assert_awaited_once()


def test_get_sessionmaker_without_database_is_503():
    with pytest.raises(HTTPException) as info:
        get_sessionmaker(_request(None))
    assert info.value.status_code == 503


async def test_get_or_create_conversation_reuses_existing(db_session):
    existing = Conversation(id=uuid.uuid4())
    db_session.get.return_value = existing
    assert await repository.get_or_create_conversation(db_session, existing.id) is existing
    db_session.add.assert_not_called()


async def test_save_user_message_creates_conversation_with_given_id(db_session):
    sid = uuid.uuid4()
    message = await repository.save_user_message(db_session, sid, "Dose ?", "paracetamol", "rcp")
    conversation, saved = db_session.added
    assert isinstance(conversation, Conversation) and conversation.id == sid
    assert saved is message and (message.role, message.category) == ("user", "rcp")
    db_session.flush.assert_awaited_once()
    db_session.commit.assert_awaited_once()


async def test_save_assistant_message_records_latencies_and_citations(db_session):
    citation = Citation(1, "c1", "ibuprofene_rcp", "ibuprofene", "rcp", "4.6 Grossesse", "4.6", 12, "texte",
                        rerank_score=0.9)  # fmt: skip
    answer = RAGAnswer("q", "Non [1].", [citation], Latencies(100.0, 50.0, 700.0, 2000.0))
    message = await repository.save_assistant_message(
        db_session, uuid.uuid4(), "Non [1].", [citation], "ok", answer, "ibuprofene"
    )
    assert isinstance(message, Message) and message.status == "ok" and message.refused is False
    assert (message.ttft_ms, message.latency_ms, message.total_latency_ms) == (700.0, 150.0, 2000.0)
    assert message.confidence == 0.9
    (record,) = message.citations
    assert (record.source, record.page, record.rubrique_num) == ("ibuprofene_rcp.pdf", 12, "4.6")


async def test_save_assistant_message_without_answer_keeps_metrics_empty(db_session):
    message = await repository.save_assistant_message(db_session, uuid.uuid4(), "Début", [], "interrupted")
    assert (message.ttft_ms, message.latency_ms, message.confidence, message.refused) == (
        None,
        None,
        None,
        False,
    )


async def test_pharmacy_availability_returns_plain_dicts(db_session):
    row = {"pharmacie_id": 1, "nom": "P", "ville": "Tunis", "quantite": 3}
    db_session.execute.return_value = SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: [row]))
    assert await repository.pharmacy_availability(db_session, "ibuprofene", "Tunis") == [row]
    sql, params = db_session.execute.await_args.args
    assert sql is repository.AVAILABILITY_SQL and params == {"medicament": "ibuprofene", "ville": "Tunis"}
