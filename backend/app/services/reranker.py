"""Reranking par cross-encoder : les 20 candidats fusionnés → top-5 avec leur score.

Le cross-encoder lit la question et le passage ensemble : plus lent qu'une recherche vectorielle,
mais bien meilleur pour classer quelques dizaines de candidats. Le modèle est injecté (il suffit
d'une méthode predict(paires) -> scores), donc testable avec un faux.

Limite : BAAI/bge-reranker-base lit au plus 512 tokens par paire ; un chunk de 1024 tokens est
tronqué (seul son début compte pour le score).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.services.retrieval import Candidate


class CrossEncoderModel(Protocol):
    def predict(self, sentences: Sequence[tuple[str, str]], **kwargs: Any) -> Sequence[float]: ...


@dataclass
class RerankOutput:
    candidates: list[Candidate]
    elapsed_ms: float


def load_cross_encoder(model_name: str, max_length: int = 512) -> CrossEncoderModel:
    from sentence_transformers import CrossEncoder

    model: CrossEncoderModel = CrossEncoder(model_name, max_length=max_length)
    return model


class Reranker:
    def __init__(self, model: CrossEncoderModel, batch_size: int = 16) -> None:
        self.model = model
        self.batch_size = batch_size

    def rerank(self, question: str, candidates: Sequence[Candidate], top_k: int = 5) -> RerankOutput:
        """Note chaque candidat (rerank_score) et renvoie les top_k par score décroissant.

        À score égal, l'ordre d'entrée (celui de la fusion RRF) est conservé.
        """
        if not candidates:
            return RerankOutput([], 0.0)
        started = time.perf_counter()
        raw = self.model.predict(
            [(question, c.text) for c in candidates], batch_size=self.batch_size, show_progress_bar=False
        )
        elapsed_ms = 1000 * (time.perf_counter() - started)
        scored = list(candidates)
        scores = [float(s) for s in raw]
        for cand, score in zip(scored, scores, strict=True):
            cand.rerank_score = score
        order = sorted(range(len(scored)), key=lambda i: (-scores[i], i))
        return RerankOutput([scored[i] for i in order[:top_k]], elapsed_ms)
