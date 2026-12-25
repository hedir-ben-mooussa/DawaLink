"""Configuration du backend, lue depuis les variables d'environnement et le fichier .env.

Les noms de variables sont ceux de .env.example (QDRANT_COLLECTION_NAME, RERANKER_MODEL_NAME…).
Le .env est cherché dans le dossier courant puis dans le dossier parent : le backend se lance
aussi bien depuis la racine du dépôt que depuis backend/.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "mistral": "mistral-small-latest"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_version: str = "0.5.0"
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
    # Le meilleur des rerankers comparés (MRR 0,950 contre 0,828 pour bge-reranker-base), s'il est activé.
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"

    # Recherche
    # Reranker cross-encoder sur les candidats fusionnés. Désactivé par défaut : bge-reranker-v2-m3 améliore
    # le MRR (0,922 → 0,950) mais coûte ~65 s par question sur CPU (docs/fiche_evaluation_ia.md).
    rerank_enabled: bool = False
    dense_top_k: int = Field(20, ge=1)
    sparse_top_k: int = Field(20, ge=1)
    rrf_k: int = Field(60, ge=1)
    rerank_candidates: int = Field(20, ge=1)  # candidats fusionnés notés par le reranker
    final_top_k: int = Field(5, ge=1)
    # Refus si le meilleur score du reranker est sous ce seuil (None : pas de seuil, à calibrer).
    rerank_min_score: float | None = None

    # Génération : Groq (API compatible OpenAI, défaut) ou Mistral (option conservée).
    llm_provider: Literal["groq", "mistral"] = "groq"
    # Défaut selon le fournisseur si LLM_MODEL n'est pas défini (voir _default_model).
    llm_model: str = "openai/gpt-oss-120b"
    # Modèles à raisonnement (gpt-oss) : effort minimal pour limiter le délai du premier token.
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    llm_temperature: float = Field(0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(1024, ge=1)  # raisonnement compris chez Groq
    llm_timeout_s: float = Field(60.0, gt=0)
    # 429 : un seul nouvel essai, après Retry-After (plafonné à cette durée), puis erreur.
    llm_rate_limit_max_wait_s: float = Field(10.0, ge=0)
    groq_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    mistral_api_key: SecretStr | None = None
    # Juge Ragas : autre modèle que le générateur (chez Groq, les quotas gratuits sont par modèle).
    ragas_judge_model: str = "openai/gpt-oss-20b"

    @model_validator(mode="after")
    def _default_model(self) -> Settings:
        if self.llm_provider == "mistral":
            if "llm_model" not in self.model_fields_set:
                self.llm_model = DEFAULT_MODELS["mistral"]
            if "ragas_judge_model" not in self.model_fields_set:
                self.ragas_judge_model = DEFAULT_MODELS["mistral"]
        return self

    @property
    def llm_key_env(self) -> str:
        """Nom de la variable de la clé du fournisseur choisi (messages d'erreur)."""
        return f"{self.llm_provider.upper()}_API_KEY"

    @property
    def llm_api_key(self) -> str | None:
        """Clé du fournisseur choisi, None si absente ou vide."""
        secret = self.groq_api_key if self.llm_provider == "groq" else self.mistral_api_key
        value = secret.get_secret_value() if secret is not None else ""
        return value or None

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
