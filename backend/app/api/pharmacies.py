"""GET /api/v1/pharmacies/availability : stock d'un médicament (tables pharmacie et stock de db/init)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repository
from app.db.session import get_session
from app.schemas import MEDICAMENTS, AvailabilityDTO, ErrorDTO, PharmacyStockDTO, normalize_label

router = APIRouter(prefix="/api/v1/pharmacies", tags=["pharmacies"])


@router.get(
    "/availability",
    summary="Disponibilité d'un médicament dans les pharmacies",
    response_model=AvailabilityDTO,
    responses={422: {"description": "Médicament inconnu."}, 503: {"model": ErrorDTO}},
)
async def availability(
    session: Annotated[AsyncSession, Depends(get_session)],
    medicament: Annotated[
        str,
        Query(
            min_length=2,
            max_length=40,
            description=f"Un de : {', '.join(MEDICAMENTS)}",
            examples=["ibuprofene"],
        ),
    ],
    ville: Annotated[
        str | None, Query(max_length=60, description="Filtre sur la ville", examples=["Tunis"])
    ] = None,
) -> AvailabilityDTO:
    name = normalize_label(medicament)
    if name not in MEDICAMENTS:
        raise HTTPException(
            status_code=422, detail=f"Médicament inconnu : {medicament}. Valeurs : {', '.join(MEDICAMENTS)}."
        )
    rows = await repository.pharmacy_availability(session, name, ville.strip() if ville else None)
    try:
        pharmacies = [PharmacyStockDTO(**row, disponible=row["quantite"] > 0) for row in rows]
    except ValidationError as exc:  # schéma de db/init différent de l'attendu
        raise HTTPException(status_code=500, detail="Données de stock invalides.") from exc
    return AvailabilityDTO(
        medicament=name,  # type: ignore[arg-type]
        ville=ville,
        pharmacies=pharmacies,
        en_stock=sum(p.disponible for p in pharmacies),
        total_unites=sum(p.quantite for p in pharmacies),
    )
