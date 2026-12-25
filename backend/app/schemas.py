"""Schémas Pydantic v2 de l'API : requêtes, citations, événements SSE, santé, disponibilité.

Les contraintes (longueurs, valeurs permises) sont explicites : FastAPI renvoie 422 avec le détail
si elles ne sont pas respectées, et Swagger (/docs) les affiche avec les exemples.
"""

from __future__ import annotations

import unicodedata
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.models import Citation

MEDICAMENTS = ("amoxicilline", "ibuprofene", "metformine", "omeprazole", "paracetamol")
Medicament = Literal["amoxicilline", "ibuprofene", "metformine", "omeprazole", "paracetamol"]
Category = Literal["rcp", "notice"]
QUESTION_MIN, QUESTION_MAX = 3, 1000


def normalize_label(value: Any) -> Any:
    """« Ibuprofène » → « ibuprofene », « RCP » → « rcp » ; chaîne vide → None."""
    if not isinstance(value, str):
        return value
    text = unicodedata.normalize("NFD", value.strip().lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text or None


MedicamentField = Annotated[Medicament | None, BeforeValidator(normalize_label)]
CategoryField = Annotated[Category | None, BeforeValidator(normalize_label)]


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "question": "L'ibuprofène est-il autorisé pendant la grossesse ?",
                    "medicament": "ibuprofene",
                },
                {
                    "question": "Quelle est la dose maximale de paracétamol chez l'adulte ?",
                    "medicament": "paracetamol",
                    "category": "rcp",
                    "session_id": "3f1c2a4e-8b7d-4c1e-9f0a-2b3c4d5e6f70",
                },
            ]
        },
    )

    question: str = Field(
        min_length=QUESTION_MIN,
        max_length=QUESTION_MAX,
        description=f"Question du pharmacien, {QUESTION_MIN} à {QUESTION_MAX} caractères (espaces retirés).",
    )
    medicament: MedicamentField = Field(
        default=None,
        description=f"Médicament du corpus : {', '.join(MEDICAMENTS)} (accents, majuscules acceptés).",
    )
    category: CategoryField = Field(default=None, description="Filtre sur le type de document.")
    session_id: UUID | None = Field(
        default=None,
        description="Conversation à poursuivre ; absente : une nouvelle conversation est créée.",
    )


class CitationDTO(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "index": 1,
                    "doc_id": "ibuprofene_rcp",
                    "source": "ibuprofene_rcp.pdf",
                    "medicament": "ibuprofene",
                    "category": "rcp",
                    "rubrique": "4.6 Fertilité, grossesse et allaitement",
                    "page": 12,
                    "content": "Grossesse — A partir du début du 6ème mois de grossesse…",
                    "rerank_score": 0.93,
                }
            ]
        }
    )

    index: int = Field(ge=1, description="Numéro de l'extrait, cité [index] dans la réponse.")
    doc_id: str = Field(description="Document : <medicament>_<rcp|notice>.")
    source: str = Field(description="Nom du PDF d'origine.")
    medicament: str
    category: str = Field(description="rcp ou notice.")
    rubrique: str = Field(
        description="Rubrique du document, ex. « 4.6 Fertilité, grossesse et allaitement »."
    )
    page: int | None = Field(default=None, ge=1, description="Page du PDF.")
    content: str = Field(description="Texte de l'extrait envoyé au LLM.")
    rerank_score: float | None = Field(default=None, description="Score du cross-encoder (0 à 1).")

    @classmethod
    def from_citation(cls, citation: Citation) -> CitationDTO:
        return cls(
            index=citation.index,
            doc_id=citation.doc_id,
            source=citation.source or f"{citation.doc_id}.pdf",
            medicament=citation.medicament,
            category=citation.category,
            rubrique=citation.rubrique,
            page=citation.page,
            content=citation.content,
            rerank_score=None if citation.rerank_score is None else round(citation.rerank_score, 4),
        )


StreamEventType = Literal["status", "sources", "token", "done", "error"]


class StreamChunkDTO(BaseModel):
    """Un événement SSE. Seuls les champs du type sont présents (les autres sont omis)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"type": "status", "message": "Recherche hybride..."},
                {
                    "type": "sources",
                    "citations": [CitationDTO.model_config["json_schema_extra"]["examples"][0]],
                },
                {"type": "token", "content": "Non, à partir du 6e mois"},
                {
                    "type": "done",
                    "sources": [],
                    "session_id": "3f1c2a4e-8b7d-4c1e-9f0a-2b3c4d5e6f70",
                    "message_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
                    "ttft_ms": 742.5,
                    "latency_ms": 512.3,
                    "total_latency_ms": 2210.8,
                    "confidence": 0.93,
                    "refused": False,
                },
                {"type": "error", "message": "Le service de génération est indisponible."},
            ]
        }
    )

    type: StreamEventType
    message: str | None = Field(default=None, description="status, error : texte pour l'utilisateur.")
    citations: list[CitationDTO] | None = Field(default=None, description="sources : extraits trouvés.")
    content: str | None = Field(default=None, description="token : morceau de réponse.")
    sources: list[CitationDTO] | None = Field(default=None, description="done : extraits de la réponse.")
    session_id: UUID | None = Field(default=None, description="done : conversation.")
    message_id: UUID | None = Field(
        default=None, description="done : message enregistré (absent si la base est indisponible)."
    )
    ttft_ms: float | None = Field(
        default=None, ge=0, description="done : délai du premier token, depuis la requête."
    )
    latency_ms: float | None = Field(default=None, ge=0, description="done : recherche + reranking.")
    total_latency_ms: float | None = Field(default=None, ge=0, description="done : durée totale.")
    confidence: float | None = Field(default=None, description="done : meilleur score du reranker.")
    refused: bool | None = Field(default=None, description="done : réponse de refus (contexte insuffisant).")

    def to_sse(self) -> str:
        return self.model_dump_json(exclude_none=True)


class ChatResponse(BaseModel):
    """Réponse complète de POST /api/v1/chat."""

    answer: str = Field(description="Réponse citée [1]…[5], ou refus explicite.")
    sources: list[CitationDTO]
    session_id: UUID
    message_id: UUID | None = None
    latency_ms: float = Field(ge=0, description="Recherche + reranking.")
    total_latency_ms: float = Field(ge=0)
    confidence: float | None = None
    refused: bool = False


class ComponentStatus(BaseModel):
    ok: bool
    detail: str | None = None


class QdrantStatus(ComponentStatus):
    collection: str
    points: int | None = None


class ModelsStatus(BaseModel):
    embedding: str | None = Field(default=None, description="Modèle d'embeddings chargé.")
    reranker: str | None = Field(default=None, description="Cross-encoder chargé.")
    bm25_chunks: int | None = Field(default=None, description="Chunks dans l'index BM25.")
    llm: str | None = Field(default=None, description="Modèle Mistral (None : clé absente).")


class HealthDTO(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "ok",
                    "version": "0.4.0",
                    "qdrant": {"ok": True, "collection": "dawalink_notices_1024", "points": 357},
                    "postgres": {"ok": True},
                    "models": {
                        "embedding": "BAAI/bge-m3",
                        "reranker": "BAAI/bge-reranker-base",
                        "bm25_chunks": 357,
                        "llm": "mistral-small-latest",
                    },
                }
            ]
        }
    )

    status: Literal["ok", "degraded"] = Field(description="degraded si un composant est en échec.")
    version: str
    qdrant: QdrantStatus
    postgres: ComponentStatus
    models: ModelsStatus


class PharmacyStockDTO(BaseModel):
    pharmacie_id: int
    nom: str
    ville: str
    adresse: str | None = None
    de_garde: bool = False
    quantite: int = Field(ge=0)
    disponible: bool = Field(description="quantite > 0")
    mis_a_jour: datetime | None = None


class AvailabilityDTO(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "medicament": "ibuprofene",
                    "ville": None,
                    "pharmacies": [
                        {
                            "pharmacie_id": 2,
                            "nom": "Pharmacie El Menzah",
                            "ville": "Tunis",
                            "adresse": "El Menzah 6",
                            "de_garde": False,
                            "quantite": 8,
                            "disponible": True,
                            "mis_a_jour": "2026-12-25T15:00:00",
                        }
                    ],
                    "en_stock": 1,
                    "total_unites": 8,
                }
            ]
        }
    )

    medicament: Medicament
    ville: str | None = None
    pharmacies: list[PharmacyStockDTO] = Field(description="Pharmacies en stock d'abord, puis de garde.")
    en_stock: int = Field(ge=0, description="Nombre de pharmacies avec quantite > 0.")
    total_unites: int = Field(ge=0)


class MessageDTO(BaseModel):
    id: UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    medicament: str | None = None
    status: str | None = Field(default=None, description="assistant : ok, refused, error, interrupted.")
    ttft_ms: float | None = None
    latency_ms: float | None = None
    total_latency_ms: float | None = None
    confidence: float | None = None
    citations: list[CitationDTO] = Field(default_factory=list)


class ConversationDTO(BaseModel):
    id: UUID
    created_at: datetime
    updated_at: datetime
    messages: list[MessageDTO]


class ErrorDTO(BaseModel):
    detail: str
