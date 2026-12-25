"""Embeddings bge-m3 (sentence-transformers), vecteurs normalisés pour la distance Cosine.

Même modèle et même normalisation que l'ingestion (scripts/ingest.py) : un vecteur de question
est comparable aux vecteurs des chunks. sentence-transformers est importé au chargement seulement.
"""

from __future__ import annotations

from collections.abc import Sequence


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"{model_name} : dimension des embeddings inconnue")
        self.dimension = int(dimension)
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        result: list[list[float]] = vectors.tolist()
        return result
