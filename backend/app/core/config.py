"""Configuration du backend, lue depuis les variables d'environnement et le fichier .env.

Les noms de variables sont ceux de .env.example (QDRANT_COLLECTION_NAME, RERANKER_MODEL_NAME…).
Le .env est cherché dans le dossier courant puis dans le dossier parent : le backend se lance
aussi bien depuis la racine du dépôt que depuis backend/.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_version: str = "0.4.0"
    # Origines autorisées par CORS (frontend Next.js). Variable : CORS_ORIGINS='["http://..."]'
    cors_origins: list[str] = ["http://localhost:3000"]

    # PostgreSQL : DATABASE_URL de .env (postgresql://…), converti pour le pilote asyncpg
    database_url: str | None = None
    db_create_tables: bool = True

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_rest_port: int = 6333
    qdrant_collection_name: str = "dawalink_notices_1024"

    # Modèles locaux
    embedding_model_name: str = "BAAI/bge-m3"
    reranker_model_name: str = "BAAI/bge-reranker-base"

    # Recherche
    dense_top_k: int = Field(20, ge=1)
    sparse_top_k: int = Field(20, ge=1)
    rrf_k: int = Field(60, ge=1)
    rerank_candidates: int = Field(20, ge=1)  # candidats fusionnés notés par le reranker
    final_top_k: int = Field(5, ge=1)
    # Refus si le meilleur score du reranker est sous ce seuil (None : pas de seuil, à calibrer).
    rerank_min_score: float | None = None

    # Génération (Mistral)
    mistral_api_key: SecretStr | None = None
    llm_model: str = "mistral-small-latest"
    llm_temperature: float = Field(0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(800, ge=1)
    llm_timeout_s: float = Field(60.0, gt=0)

    @property
    def async_database_url(self) -> str | None:
        """postgresql://… ou postgres://… → postgresql+asyncpg://… (pilote asynchrone)."""
        if not self.database_url:
            return None
        for prefix in ("postgresql+asyncpg://", "postgresql://", "postgres://"):
            if self.database_url.startswith(prefix):
                return "postgresql+asyncpg://" + self.database_url[len(prefix) :]
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()
