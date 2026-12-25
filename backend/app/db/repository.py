"""Accès aux données : historique des conversations et stock des pharmacies.

Les fonctions reçoivent une AsyncSession : les tests passent une session simulée.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import CitationRecord, Conversation, Message, utcnow
from app.models import Citation, RAGAnswer


async def get_or_create_conversation(
    session: AsyncSession, conversation_id: uuid.UUID | None
) -> Conversation:
    if conversation_id is not None:
        conversation = await session.get(Conversation, conversation_id)
        if conversation is not None:
            return conversation
    conversation = Conversation(id=conversation_id or uuid.uuid4(), created_at=utcnow(), updated_at=utcnow())
    session.add(conversation)
    await session.flush()
    return conversation


def citation_record(citation: Citation) -> CitationRecord:
    return CitationRecord(
        index=citation.index,
        doc_id=citation.doc_id,
        source=citation.source or f"{citation.doc_id}.pdf",
        medicament=citation.medicament,
        category=citation.category,
        rubrique=citation.rubrique,
        rubrique_num=citation.rubrique_num,
        page=citation.page,
        content=citation.content,
        rerank_score=citation.rerank_score,
    )


async def save_user_message(
    session: AsyncSession,
    conversation_id: uuid.UUID | None,
    question: str,
    medicament: str | None = None,
    category: str | None = None,
) -> Message:
    """Crée la conversation au besoin et enregistre la question (commit)."""
    conversation = await get_or_create_conversation(session, conversation_id)
    message = Message(
        id=uuid.uuid4(),
        conversation_id=conversation.id,
        role="user",
        content=question,
        medicament=medicament,
        category=category,
        created_at=utcnow(),
    )
    session.add(message)
    conversation.updated_at = utcnow()
    await session.commit()
    return message


async def save_assistant_message(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    content: str,
    citations: Sequence[Citation],
    status: str,
    answer: RAGAnswer | None = None,
    medicament: str | None = None,
) -> Message:
    """Enregistre la réponse, ses latences et ses citations (commit)."""
    lat = answer.latencies if answer is not None else None
    message = Message(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        role="assistant",
        content=content,
        medicament=medicament,
        status=status,
        refused=bool(answer and answer.refused),
        ttft_ms=lat.ttft_ms if lat else None,
        latency_ms=(lat.retrieval_ms + lat.rerank_ms) if lat else None,
        total_latency_ms=lat.total_ms if lat else None,
        confidence=answer.confidence if answer is not None else None,
        created_at=utcnow(),
        citations=[citation_record(c) for c in citations],
    )
    session.add(message)
    await session.commit()
    return message


async def get_conversation(session: AsyncSession, conversation_id: uuid.UUID) -> Conversation | None:
    result = await session.execute(
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .options(selectinload(Conversation.messages).selectinload(Message.citations))
    )
    return result.scalar_one_or_none()


# Tables de db/init (pharmacie, stock) : lues en SQL, jamais créées ni modifiées par le backend.
AVAILABILITY_SQL = text(
    """
    SELECT p.id AS pharmacie_id, p.nom, p.ville, p.adresse, COALESCE(p.de_garde, FALSE) AS de_garde,
           s.quantite, s.mis_a_jour
    FROM stock s
    JOIN pharmacie p ON p.id = s.pharmacie_id
    WHERE s.medicament = :medicament
      AND (CAST(:ville AS TEXT) IS NULL OR LOWER(p.ville) = LOWER(CAST(:ville AS TEXT)))
    ORDER BY (s.quantite > 0) DESC, COALESCE(p.de_garde, FALSE) DESC, s.quantite DESC, p.nom
    """
)


async def pharmacy_availability(
    session: AsyncSession, medicament: str, ville: str | None = None
) -> list[dict[str, Any]]:
    result = await session.execute(AVAILABILITY_SQL, {"medicament": medicament, "ville": ville})
    return [dict(row) for row in result.mappings().all()]
