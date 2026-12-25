"""GET /api/v1/conversations/{id} : historique d'une conversation."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repository
from app.db.models import Conversation
from app.db.session import get_session
from app.schemas import CitationDTO, ConversationDTO, ErrorDTO, MessageDTO

router = APIRouter(prefix="/api/v1", tags=["historique"])


def to_dto(conversation: Conversation) -> ConversationDTO:
    return ConversationDTO(
        id=conversation.id,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[
            MessageDTO(
                id=m.id,
                role=m.role,  # type: ignore[arg-type]
                content=m.content,
                created_at=m.created_at,
                medicament=m.medicament,
                status=m.status,
                ttft_ms=m.ttft_ms,
                latency_ms=m.latency_ms,
                total_latency_ms=m.total_latency_ms,
                confidence=m.confidence,
                citations=[
                    CitationDTO(
                        index=c.index,
                        doc_id=c.doc_id,
                        source=c.source,
                        medicament=c.medicament,
                        category=c.category,
                        rubrique=c.rubrique,
                        page=c.page,
                        content=c.content,
                        rerank_score=c.rerank_score,
                    )
                    for c in m.citations
                ],
            )
            for m in conversation.messages
        ],
    )


@router.get(
    "/conversations/{conversation_id}",
    summary="Historique d'une conversation (questions, réponses, citations, latences)",
    response_model=ConversationDTO,
    responses={404: {"model": ErrorDTO}, 503: {"model": ErrorDTO}},
)
async def get_conversation(
    conversation_id: uuid.UUID, session: Annotated[AsyncSession, Depends(get_session)]
) -> ConversationDTO:
    conversation = await repository.get_conversation(session, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation introuvable.")
    return to_dto(conversation)
