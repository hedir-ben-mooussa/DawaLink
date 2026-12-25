"""POST /api/v1/chat/stream (SSE) et POST /api/v1/chat (réponse complète).

Événements SSE (une ligne « data: <json> » par événement, dans cet ordre) :
    status  → {"type":"status","message":"Recherche hybride..."}
    sources → {"type":"sources","citations":[...]}
    status  → {"type":"status","message":"Génération de la réponse..."}
    token…  → {"type":"token","content":"..."}
    done    → {"type":"done","sources":[...],"session_id":..,"message_id":..,"ttft_ms":..,
               "latency_ms":..,"total_latency_ms":..,"confidence":..,"refused":..}
    error   → {"type":"error","message":"..."}  (remplace done en cas d'échec)

Si le client se déconnecte, sse-starlette annule le générateur : le stream du LLM est fermé
(aclosing dans le moteur) et la réponse partielle est enregistrée avec le statut « interrupted ».
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sse_starlette import EventSourceResponse

from app.api.deps import get_optional_sessionmaker, get_services
from app.db import repository
from app.models import Citation, RAGAnswer
from app.schemas import ChatResponse, CitationDTO, ErrorDTO, QueryRequest, StreamChunkDTO
from app.services.container import AppServices

logger = logging.getLogger("dawalink")
router = APIRouter(prefix="/api/v1", tags=["chat"])

Sessionmaker = async_sessionmaker[AsyncSession] | None


def llm_error_message(exc: BaseException) -> str:
    """Message lisible pour l'utilisateur, sans détail interne ni secret."""
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "raw_response", None), "status_code", None
    )
    if status in (401, 403):
        return f"Le service de génération refuse la clé API (HTTP {status})."
    if status == 402:
        return "Le service de génération n'a pas d'abonnement actif (HTTP 402)."
    if status == 429:
        return (
            "Limite de débit du service de génération atteinte (HTTP 429), même après un nouvel essai : "
            "réessayez dans une minute."
        )
    if isinstance(exc, TimeoutError):
        return "Le service de génération n'a pas répondu à temps."
    if isinstance(status, int) and 400 <= status < 500:
        return f"Le service de génération a refusé la requête (HTTP {status})."
    return "Le service de génération est indisponible."


def missing_key_message(services: AppServices) -> str:
    return f"{services.settings.llm_key_env} absente : génération impossible."


def latency_ms(answer: RAGAnswer) -> float:
    return round(answer.latencies.retrieval_ms + answer.latencies.rerank_ms, 1)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


async def persist_user(maker: Sessionmaker, session_id: uuid.UUID, request: QueryRequest) -> uuid.UUID | None:
    """Enregistre la question ; renvoie l'id de conversation, ou None si la base est indisponible."""
    if maker is None:
        return None
    try:
        async with maker() as session:
            message = await repository.save_user_message(
                session, session_id, request.question, request.medicament, request.category
            )
            return message.conversation_id
    except Exception as exc:
        logger.warning("Historique non enregistré (question) : %s: %s", type(exc).__name__, exc)
        return None


async def persist_assistant(
    maker: Sessionmaker,
    conversation_id: uuid.UUID | None,
    content: str,
    citations: list[Citation],
    status: str,
    answer: RAGAnswer | None,
    medicament: str | None,
) -> uuid.UUID | None:
    if maker is None or conversation_id is None:
        return None
    try:
        async with maker() as session:
            message = await repository.save_assistant_message(
                session, conversation_id, content, citations, status, answer, medicament
            )
            return message.id
    except Exception as exc:
        logger.warning("Historique non enregistré (réponse) : %s: %s", type(exc).__name__, exc)
        return None


async def chat_events(
    request: QueryRequest, services: AppServices, maker: Sessionmaker
) -> AsyncIterator[str]:
    """Générateur des événements SSE (JSON). Testable sans serveur."""
    session_id = request.session_id or uuid.uuid4()
    yield StreamChunkDTO(type="status", message="Recherche hybride...").to_sse()
    if services.rag.llm is None:
        yield StreamChunkDTO(type="error", message=missing_key_message(services)).to_sse()
        return

    conversation_id = await persist_user(maker, session_id, request)
    citations: list[Citation] = []
    parts: list[str] = []
    answer: RAGAnswer | None = None
    try:
        async for event in services.rag.stream_answer(request.question, request.medicament, request.category):
            if event.type == "citations":
                citations = event.data
                dtos = [CitationDTO.from_citation(c) for c in citations]
                yield StreamChunkDTO(type="sources", citations=dtos).to_sse()
                yield StreamChunkDTO(type="status", message="Génération de la réponse...").to_sse()
            elif event.type == "token":
                parts.append(event.data)
                yield StreamChunkDTO(type="token", content=event.data).to_sse()
            elif event.type == "done":
                answer = event.data
    except asyncio.CancelledError:
        # Client déconnecté : la génération est arrêtée ; on garde la réponse partielle.
        logger.info("Client déconnecté après %d tokens : génération arrêtée", len(parts))
        await asyncio.shield(
            persist_assistant(
                maker, conversation_id, "".join(parts), citations, "interrupted", None, request.medicament
            )
        )
        raise
    except Exception as exc:
        logger.exception("Erreur pendant la génération")
        message = llm_error_message(exc)
        await persist_assistant(maker, conversation_id, message, citations, "error", None, request.medicament)
        yield StreamChunkDTO(type="error", message=message).to_sse()
        return

    assert answer is not None
    status = "refused" if answer.refused else "ok"
    message_id = await persist_assistant(
        maker, conversation_id, answer.answer, answer.citations, status, answer, request.medicament
    )
    lat = answer.latencies
    yield StreamChunkDTO(
        type="done",
        sources=[CitationDTO.from_citation(c) for c in answer.citations],
        session_id=conversation_id or session_id,
        message_id=message_id,
        ttft_ms=_round(lat.ttft_ms),
        latency_ms=latency_ms(answer),
        total_latency_ms=_round(lat.total_ms),
        confidence=answer.confidence,
        refused=answer.refused,
    ).to_sse()


STREAM_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Flux text/event-stream : une ligne « data: <StreamChunkDTO JSON> » par événement.",
        "model": StreamChunkDTO,
        "content": {"text/event-stream": {"schema": {"$ref": "#/components/schemas/StreamChunkDTO"}}},
    },
    422: {"description": "Requête invalide (question vide ou trop longue, médicament inconnu…)."},
}


@router.post(
    "/chat/stream",
    summary="Question → réponse citée en streaming (SSE)",
    response_class=EventSourceResponse,
    responses=STREAM_RESPONSES,
)
async def chat_stream(
    request: QueryRequest,
    services: Annotated[AppServices, Depends(get_services)],
    maker: Annotated[Sessionmaker, Depends(get_optional_sessionmaker)],
) -> EventSourceResponse:
    return EventSourceResponse(chat_events(request, services, maker), ping=15)


@router.post(
    "/chat",
    summary="Question → réponse citée complète (sans streaming)",
    response_model=ChatResponse,
    responses={
        502: {"model": ErrorDTO, "description": "Erreur du service de génération."},
        503: {"model": ErrorDTO, "description": "Clé API du fournisseur de LLM absente."},
    },  # fmt: skip
)
async def chat(
    request: QueryRequest,
    services: Annotated[AppServices, Depends(get_services)],
    maker: Annotated[Sessionmaker, Depends(get_optional_sessionmaker)],
) -> ChatResponse:
    if services.rag.llm is None:
        raise HTTPException(status_code=503, detail=missing_key_message(services))
    session_id = request.session_id or uuid.uuid4()
    conversation_id = await persist_user(maker, session_id, request)
    try:
        answer = await services.rag.answer(request.question, request.medicament, request.category)
    except Exception as exc:
        logger.exception("Erreur pendant la génération")
        message = llm_error_message(exc)
        await persist_assistant(maker, conversation_id, message, [], "error", None, request.medicament)
        raise HTTPException(status_code=502, detail=message) from exc
    status = "refused" if answer.refused else "ok"
    message_id = await persist_assistant(
        maker, conversation_id, answer.answer, answer.citations, status, answer, request.medicament
    )
    return ChatResponse(
        answer=answer.answer,
        sources=[CitationDTO.from_citation(c) for c in answer.citations],
        session_id=conversation_id or session_id,
        message_id=message_id,
        latency_ms=latency_ms(answer),
        total_latency_ms=round(answer.latencies.total_ms, 1),
        confidence=answer.confidence,
        refused=answer.refused,
    )
