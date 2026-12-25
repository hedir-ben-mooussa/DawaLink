import asyncio
import json
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from api_fakes import (
    FailingLLM,
    FakeDBEngine,
    SlowLLM,
    client_for,
    make_services,
    mock_session,
    parse_sse,
    qdrant_mock,
)

from app.api.chat import chat_events, llm_error_message
from app.db.models import CitationRecord, Conversation, Message
from app.db.session import get_session
from app.main import create_app
from app.schemas import QueryRequest

QUESTION = {"question": "L'ibuprofène est-il autorisé pendant la grossesse ?", "medicament": "ibuprofene"}


# --------------------------------------------------------------------------- /health


async def test_health_ok(client, qdrant):
    response = await client.get("/health")
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok" and body["version"] == "0.5.0"
    assert body["qdrant"] == {"ok": True, "detail": None, "collection": "test_collection", "points": 357}
    assert body["postgres"]["ok"] is True
    assert body["models"]["llm"] == "openai/gpt-oss-120b"
    assert body["models"]["reranker"] == "BAAI/bge-reranker-v2-m3"
    qdrant.count.assert_called_once_with("test_collection", exact=True)


async def test_health_degraded_when_qdrant_and_postgres_fail():
    services = make_services(qdrant=qdrant_mock(fail=True), db_engine=FakeDBEngine(fail=True))
    async with client_for(create_app(services)) as client:
        body = (await client.get("/health")).json()
    assert body["status"] == "degraded"
    assert body["qdrant"]["ok"] is False and "injoignable" in body["qdrant"]["detail"]
    assert body["postgres"]["ok"] is False


async def test_health_without_database():
    async with client_for(create_app(make_services(with_db=False))) as client:
        body = (await client.get("/health")).json()
    assert body["postgres"] == {"ok": False, "detail": "DATABASE_URL absente"}


# --------------------------------------------------------------------------- SSE


async def test_chat_stream_event_order_and_format(client):
    response = await client.post("/api/v1/chat/stream", json=QUESTION)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: " in response.text and "\n\n" in response.text.replace("\r\n", "\n")

    events = parse_sse(response.text)
    assert [e["type"] for e in events] == ["status", "sources", "status", "token", "token", "done"]
    assert events[0] == {"type": "status", "message": "Recherche hybride..."}
    citations = events[1]["citations"]
    assert [c["index"] for c in citations] == [1, 2]
    assert citations[0]["source"] == "ibuprofene_rcp.pdf" and citations[0]["page"] == 12
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Contre-indiqué [1]."
    done = events[-1]
    assert done["sources"] == citations
    assert {"ttft_ms", "latency_ms", "total_latency_ms", "confidence", "session_id", "message_id"} <= set(
        done
    )
    assert done["ttft_ms"] <= done["total_latency_ms"]
    assert done["confidence"] == 2.0 and done["refused"] is False  # 2 × « grossesse » dans [1]


async def test_chat_stream_persists_question_answer_and_citations(client, services):
    events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
    added = services.session.added
    conversation = next(o for o in added if isinstance(o, Conversation))
    user, assistant = [o for o in added if isinstance(o, Message)]
    assert (user.role, user.content, user.medicament) == ("user", QUESTION["question"], "ibuprofene")
    assert assistant.role == "assistant" and assistant.status == "ok"
    assert assistant.content == "Contre-indiqué [1]." and assistant.ttft_ms is not None
    assert [c.doc_id for c in assistant.citations] == ["ibuprofene_rcp", "ibuprofene_notice"]
    assert all(isinstance(c, CitationRecord) for c in assistant.citations)
    assert user.conversation_id == assistant.conversation_id == conversation.id
    assert events[-1]["session_id"] == str(conversation.id)
    assert events[-1]["message_id"] == str(assistant.id)
    assert services.session.commit.await_count == 2


async def test_chat_stream_reuses_session_id():
    sid = str(uuid.uuid4())
    services = make_services()
    async with client_for(create_app(services)) as client:
        events = parse_sse(
            (await client.post("/api/v1/chat/stream", json={**QUESTION, "session_id": sid})).text
        )
    assert events[-1]["session_id"] == sid


async def test_chat_stream_llm_error_sends_error_event():
    services = make_services(llm=FailingLLM(402))
    async with client_for(create_app(services)) as client:
        events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
    assert [e["type"] for e in events] == ["status", "sources", "status", "error"]
    assert "402" in events[-1]["message"] and "Exception" not in events[-1]["message"]
    assistant = [o for o in services.session.added if isinstance(o, Message)][-1]
    assert assistant.status == "error"


async def test_chat_stream_without_database_still_answers():
    async with client_for(create_app(make_services(with_db=False))) as client:
        events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
    assert events[-1]["type"] == "done" and "message_id" not in events[-1]


async def test_chat_stream_refusal_without_context():
    services = make_services(rag_candidates=[])
    async with client_for(create_app(services)) as client:
        events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
    assert events[1] == {"type": "sources", "citations": []}
    assert events[-1]["refused"] is True
    assert services.rag.llm.messages == []  # LLM jamais appelé


async def test_client_disconnect_stops_generation_and_keeps_partial_answer():
    llm = SlowLLM()
    services = make_services(llm=llm)
    events: list[str] = []

    async def consume():
        async for event in chat_events(QueryRequest(**QUESTION), services, services.sessionmaker):
            events.append(event)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(llm.first_token.wait(), 5)
    await asyncio.sleep(0)
    task.cancel()  # ce que fait sse-starlette quand le client se déconnecte
    with pytest.raises(asyncio.CancelledError):
        await task
    assert llm.closed  # le stream du LLM est fermé
    assert json.loads(events[-1]) == {"type": "token", "content": "Début"}
    assistant = [o for o in services.session.added if isinstance(o, Message)][-1]
    assert (assistant.status, assistant.content) == ("interrupted", "Début")


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "  "},
        {"question": "x" * 1001},
        {"question": "Dose ?", "medicament": "aspirine"},
        {"question": "Dose ?", "session_id": "abc"},
        {},
    ],
)
async def test_chat_stream_rejects_invalid_requests(client, body):
    response = await client.post("/api/v1/chat/stream", json=body)
    assert response.status_code == 422


# --------------------------------------------------------------------------- POST /chat


async def test_chat_full_answer(client):
    response = await client.post("/api/v1/chat", json=QUESTION)
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Contre-indiqué au 3e trimestre [1]."
    assert [s["doc_id"] for s in body["sources"]] == ["ibuprofene_rcp", "ibuprofene_notice"]
    assert body["message_id"] is not None and body["refused"] is False


async def test_chat_full_llm_error_is_502():
    async with client_for(create_app(make_services(llm=FailingLLM(429)))) as client:
        response = await client.post("/api/v1/chat", json=QUESTION)
    assert response.status_code == 502 and "429" in response.json()["detail"]


# --------------------------------------------------------------------------- historique


def conversation_fixture() -> Conversation:
    now = datetime(2026, 12, 25, 16, 0, tzinfo=UTC)
    conv = Conversation(id=uuid.uuid4(), created_at=now, updated_at=now)
    user = Message(id=uuid.uuid4(), role="user", content="Grossesse ?", created_at=now, citations=[])
    assistant = Message(
        id=uuid.uuid4(), role="assistant", content="Non [1].", status="ok", ttft_ms=700.0, created_at=now,
        citations=[CitationRecord(index=1, doc_id="ibuprofene_rcp", source="ibuprofene_rcp.pdf",
                                  medicament="ibuprofene", category="rcp", rubrique="4.6 Grossesse",
                                  rubrique_num="4.6", page=12, content="texte", rerank_score=0.9)],
    )  # fmt: skip
    conv.messages = [user, assistant]
    return conv


def app_with_session(session):
    app = create_app(make_services())

    async def override():
        yield session

    app.dependency_overrides[get_session] = override
    return app


async def test_get_conversation():
    conv = conversation_fixture()
    session = mock_session()
    session.execute.return_value = MagicMock(scalar_one_or_none=MagicMock(return_value=conv))
    async with client_for(app_with_session(session)) as client:
        response = await client.get(f"/api/v1/conversations/{conv.id}")
    body = response.json()
    assert response.status_code == 200
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert body["messages"][1]["citations"][0]["rubrique"] == "4.6 Grossesse"
    assert body["messages"][1]["ttft_ms"] == 700.0


async def test_get_conversation_not_found_and_bad_id():
    session = mock_session()
    session.execute.return_value = MagicMock(scalar_one_or_none=MagicMock(return_value=None))
    async with client_for(app_with_session(session)) as client:
        assert (await client.get(f"/api/v1/conversations/{uuid.uuid4()}")).status_code == 404
        assert (await client.get("/api/v1/conversations/pas-un-uuid")).status_code == 422


async def test_conversation_without_database_is_503():
    async with client_for(create_app(make_services(with_db=False))) as client:
        assert (await client.get(f"/api/v1/conversations/{uuid.uuid4()}")).status_code == 503


# --------------------------------------------------------------------------- disponibilité


async def test_availability_reads_stock_rows():
    rows = [
        {"pharmacie_id": 2, "nom": "Pharmacie El Menzah", "ville": "Tunis", "adresse": "El Menzah 6",
         "de_garde": False, "quantite": 8, "mis_a_jour": datetime(2026, 12, 25)},
        {"pharmacie_id": 1, "nom": "Pharmacie Centrale", "ville": "Tunis", "adresse": None,
         "de_garde": True, "quantite": 0, "mis_a_jour": None},
    ]  # fmt: skip
    session = mock_session()
    session.execute.return_value = SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: rows))
    async with client_for(app_with_session(session)) as client:
        response = await client.get("/api/v1/pharmacies/availability", params={"medicament": "Ibuprofène"})
    body = response.json()
    assert response.status_code == 200
    assert body["medicament"] == "ibuprofene" and body["en_stock"] == 1 and body["total_unites"] == 8
    assert [p["disponible"] for p in body["pharmacies"]] == [True, False]
    assert session.execute.await_args.args[1] == {"medicament": "ibuprofene", "ville": None}


async def test_availability_unknown_or_missing_medicament():
    session = mock_session()
    async with client_for(app_with_session(session)) as client:
        assert (
            await client.get("/api/v1/pharmacies/availability", params={"medicament": "aspirine"})
        ).status_code == 422
        assert (await client.get("/api/v1/pharmacies/availability")).status_code == 422
    session.execute.assert_not_awaited()


# --------------------------------------------------------------------------- CORS et OpenAPI


async def test_cors_allows_frontend_origin(client):
    response = await client.options(
        "/api/v1/chat/stream",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_openapi_has_no_empty_schema(app):
    schema = app.openapi()
    components = schema["components"]["schemas"]
    for name in (
        "QueryRequest",
        "CitationDTO",
        "StreamChunkDTO",
        "HealthDTO",
        "AvailabilityDTO",
        "ChatResponse",
    ):
        assert components[name].get("properties"), name
    stream = schema["paths"]["/api/v1/chat/stream"]["post"]["responses"]["200"]["content"]
    assert "text/event-stream" in stream and stream["text/event-stream"]["schema"]
    for path in schema["paths"].values():
        for op in path.values():
            for response in op["responses"].values():
                for media in response.get("content", {}).values():
                    assert media.get("schema") not in ({}, None), op["summary"]


def test_settings_async_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)  # .env chargé par scripts/config.py
    from app.core.config import Settings

    s = Settings(_env_file=None, database_url="postgresql://u:p@h:5432/db")
    assert s.async_database_url == "postgresql+asyncpg://u:p@h:5432/db"
    assert Settings(_env_file=None).async_database_url is None


# --------------------------------------------------------------------------- erreurs et dégradations


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (SimpleNamespace(status_code=401), "refuse la clé API (HTTP 401)"),
        (SimpleNamespace(status_code=403), "refuse la clé API (HTTP 403)"),
        (SimpleNamespace(raw_response=SimpleNamespace(status_code=402)), "abonnement actif (HTTP 402)"),
        (SimpleNamespace(status_code=429), "Limite de débit du service de génération atteinte (HTTP 429)"),
        (SimpleNamespace(status_code=400), "a refusé la requête (HTTP 400)"),
        (TimeoutError(), "n'a pas répondu à temps"),
        (RuntimeError("secret interne"), "est indisponible"),
    ],
)
def test_llm_error_message_is_readable_and_hides_details(exc, expected):
    message = llm_error_message(exc)
    assert expected in message and "secret" not in message


async def test_without_llm_key_stream_sends_error_and_chat_is_503():
    services = make_services()
    services.rag.llm = None
    async with client_for(create_app(services)) as client:
        events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
        response = await client.post("/api/v1/chat", json=QUESTION)
    assert [e["type"] for e in events] == ["status", "error"]
    assert "GROQ_API_KEY absente" in events[-1]["message"]
    assert response.status_code == 503
    services.session.commit.assert_not_awaited()  # rien n'est enregistré


async def test_database_failure_does_not_break_the_answer(services, client):
    services.session.commit = AsyncMock(side_effect=OSError("PostgreSQL injoignable"))
    events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
    body = (await client.post("/api/v1/chat", json=QUESTION)).json()
    assert events[-1]["type"] == "done" and "message_id" not in events[-1]
    assert body["message_id"] is None and body["answer"]


async def test_services_not_loaded_yet_is_503(app, client):
    del app.state.services
    response = await client.get("/health")
    assert response.status_code == 503 and response.json() == {"detail": "Service en cours de démarrage."}


async def test_availability_with_invalid_stock_rows_is_500():
    rows = [{"pharmacie_id": 1, "nom": "P", "ville": "Tunis", "adresse": None, "de_garde": False,
             "quantite": -1, "mis_a_jour": None}]  # fmt: skip
    session = mock_session()
    session.execute.return_value = SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: rows))
    async with client_for(app_with_session(session)) as client:
        response = await client.get("/api/v1/pharmacies/availability", params={"medicament": "ibuprofene"})
    assert response.status_code == 500 and response.json()["detail"] == "Données de stock invalides."


async def test_availability_city_filter_is_trimmed(db_session):
    db_session.execute.return_value = SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: []))
    async with client_for(app_with_session(db_session)) as client:
        body = (
            await client.get(
                "/api/v1/pharmacies/availability", params={"medicament": "metformine", "ville": " Sfax "}
            )
        ).json()
    assert body == {"medicament": "metformine", "ville": " Sfax ", "pharmacies": [], "en_stock": 0,
                    "total_unites": 0}  # fmt: skip
    assert db_session.execute.await_args.args[1] == {"medicament": "metformine", "ville": "Sfax"}


async def test_answer_not_saved_but_question_saved(services, client, caplog):
    services.session.commit = AsyncMock(side_effect=[None, OSError("disque plein")])
    events = parse_sse((await client.post("/api/v1/chat/stream", json=QUESTION)).text)
    done = events[-1]
    assert done["type"] == "done" and "message_id" not in done and done["session_id"]
    assert "Historique non enregistré (réponse) : OSError: disque plein" in caplog.text
