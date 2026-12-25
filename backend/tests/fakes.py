"""Faux composants pour tester le moteur sans modèle, sans Qdrant et sans réseau."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace

from app.services.retrieval import Candidate, RetrievalOutput


def payload(doc_id: str, rubrique: str, content: str, page: int = 1, chunk_index: int = 0) -> dict:
    medicament, category = doc_id.split("_")
    return {
        "doc_id": doc_id,
        "medicament": medicament,
        "category": category,
        "rubrique": rubrique,
        "rubrique_num": rubrique.split(" ", 1)[0],
        "page": page,
        "content": content,
        "chunk_id": f"{doc_id}_c{chunk_index:04d}",
        "chunk_index": chunk_index,
    }


class FakeRetriever:
    def __init__(self, fused: list[Candidate]) -> None:
        self.fused = fused
        self.calls: list[tuple] = []

    def search(self, question, medicament=None, category=None) -> RetrievalOutput:
        self.calls.append((question, medicament, category))
        return RetrievalOutput(dense=list(self.fused), sparse=[], fused=list(self.fused),
                               timings_ms={"retrieval_ms": 12.0})  # fmt: skip


class KeywordCrossEncoder:
    """Score = nombre d'occurrences d'un mot-clé dans le passage."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.pairs: list[tuple[str, str]] = []

    def predict(self, sentences: Sequence[tuple[str, str]], **kwargs) -> list[float]:
        self.pairs = list(sentences)
        return [float(passage.lower().count(self.keyword)) for _, passage in sentences]


class FakeLLM:
    def __init__(self, text: str = "Réponse [1].", tokens: Sequence[str] = ("Réponse ", "[1].")) -> None:
        self.text = text
        self.tokens = list(tokens)
        self.messages: list[list[dict]] = []

    async def complete(self, messages):
        self.messages.append(messages)
        return self.text

    async def stream(self, messages) -> AsyncIterator[str]:
        self.messages.append(messages)
        for token in self.tokens:
            yield token


class FakeEmbedder:
    """Vecteur à 3 dimensions selon des mots-clés : assez pour ordonner une recherche dense."""

    KEYWORDS = ("grossesse", "surdosage", "posologie")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            v = [1.0 if k in text.lower() else 0.0 for k in self.KEYWORDS]
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            vectors.append([x / norm if norm else 0.0 for x in v] if any(v) else [0.0, 0.0, 1.0])
        return vectors


# Objets imitant les réponses du SDK Mistral
def mistral_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def mistral_event(delta: str | None) -> SimpleNamespace:
    choices = [] if delta is None else [SimpleNamespace(delta=SimpleNamespace(content=delta))]
    return SimpleNamespace(data=SimpleNamespace(choices=choices))
