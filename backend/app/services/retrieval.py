"""Recherche hybride : dense (Qdrant, bge-m3) + lexicale (BM25), fusionnées par RRF.

- Dense : la question est encodée par bge-m3 (vecteur normalisé, distance Cosine) puis cherchée
  dans Qdrant, top-20, avec un filtre optionnel medicament / category.
- Lexicale : un index BM25 (rank-bm25) est construit au démarrage à partir de tous les chunks de
  la collection (scroll Qdrant). Le même filtre est appliqué aux scores BM25.
- Fusion : Reciprocal Rank Fusion, score = Σ 1 / (k + rang), k = 60 (rrf_fuse, fonction pure).

Le modèle d'embeddings et le client Qdrant sont injectés : les tests utilisent des faux.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

RRF_K = 60
SCROLL_BATCH = 256

# Mots vides français courants (sans accents : la tokenisation les retire avant le filtrage).
FRENCH_STOPWORDS = frozenset(
    """
    a au aux avec ce ces cet cette dans de des du elle en est et etre il ils je la le les leur lui
    ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sont
    sur ta te tes toi ton tu un une vos votre vous y d l j m n s t c ete faut peut quel quelle
    quels quelles quoi si plus tres
    """.split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class Candidate:
    """Un chunk candidat, avec ses rangs (1 = premier) et scores dans chaque recherche."""

    id: str
    payload: dict[str, Any]
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def text(self) -> str:
        return passage_text(self.payload)


@dataclass
class RetrievalOutput:
    dense: list[Candidate]
    sparse: list[Candidate]
    fused: list[Candidate]
    timings_ms: dict[str, float] = field(default_factory=dict)


def passage_text(payload: Mapping[str, Any]) -> str:
    """Texte d'un chunk pour BM25 et le reranker : titre de rubrique + contenu."""
    rubrique = str(payload.get("rubrique", "")).strip()
    content = str(payload.get("content", "")).strip()
    return f"{rubrique}\n{content}" if rubrique else content


# --------------------------------------------------------------------------- fonctions pures


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize_fr(text: str) -> list[str]:
    """Minuscules, accents retirés, découpage alphanumérique, mots vides et lettres isolées retirés.

    « L'ibuprofène pendant la grossesse ? » → ["ibuprofene", "pendant", "grossesse"].
    Les nombres sont gardés (« 400 », « 4 ») : un dosage ou un numéro de rubrique est un terme exact.
    """
    tokens = TOKEN_RE.findall(strip_accents(text.lower()))
    return [t for t in tokens if t not in FRENCH_STOPWORDS and (len(t) > 1 or t.isdigit())]


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion : score(d) = Σ_listes 1 / (k + rang de d), rang à partir de 1.

    Renvoie (id, score) par score décroissant ; à égalité, l'ordre de première apparition
    (liste 1 avant liste 2, rang croissant) départage, pour un résultat déterministe.
    """
    if k <= 0:
        raise ValueError("k doit être > 0")
    scores: dict[str, float] = {}
    first_seen: dict[str, tuple[int, int]] = {}
    for list_index, ranking in enumerate(rankings):
        seen_in_list: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen_in_list:  # un doublon dans une même liste ne compte qu'une fois
                continue
            seen_in_list.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(doc_id, (rank, list_index))
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


def matches_filter(payload: Mapping[str, Any], medicament: str | None, category: str | None) -> bool:
    for key, value in (("medicament", medicament), ("category", category)):
        if value and str(payload.get(key, "")).lower() != value.lower():
            return False
    return True


def build_filter(medicament: str | None = None, category: str | None = None) -> models.Filter | None:
    """Filtre Qdrant sur medicament et/ou category (valeurs en minuscules, comme le payload)."""
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value.lower()))
        for key, value in (("medicament", medicament), ("category", category))
        if value
    ]
    return models.Filter(must=conditions) if conditions else None


# --------------------------------------------------------------------------- BM25


class BM25Index:
    """Index BM25 en mémoire sur les chunks (id, payload)."""

    def __init__(self, chunks: Iterable[tuple[str, Mapping[str, Any]]]) -> None:
        self.ids: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        corpus: list[list[str]] = []
        for chunk_id, payload in chunks:
            self.ids.append(str(chunk_id))
            self.payloads.append(dict(payload))
            corpus.append(tokenize_fr(passage_text(payload)))
        if not corpus:
            raise ValueError("BM25Index : aucun chunk à indexer")
        self._bm25 = BM25Okapi(corpus)

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_qdrant(cls, client: QdrantClient, collection: str) -> BM25Index:
        """Lit tous les points de la collection (payload seul, sans vecteurs)."""
        chunks: list[tuple[str, dict[str, Any]]] = []
        offset = None
        while True:
            points, offset = client.scroll(
                collection, limit=SCROLL_BATCH, offset=offset, with_payload=True, with_vectors=False
            )
            chunks += [(str(p.id), p.payload or {}) for p in points]
            if offset is None:
                break
        return cls(chunks)

    def search(
        self, query: str, top_k: int, medicament: str | None = None, category: str | None = None
    ) -> list[Candidate]:
        tokens = tokenize_fr(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        allowed = [
            i for i, payload in enumerate(self.payloads) if matches_filter(payload, medicament, category)
        ]
        allowed = [i for i in allowed if scores[i] > 0]
        allowed.sort(key=lambda i: (-scores[i], i))
        return [
            Candidate(id=self.ids[i], payload=self.payloads[i], bm25_rank=rank, bm25_score=float(scores[i]))
            for rank, i in enumerate(allowed[:top_k], start=1)
        ]


# --------------------------------------------------------------------------- recherche hybride


class HybridRetriever:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        bm25: BM25Index | None = None,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = RRF_K,
    ) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.bm25 = bm25 if bm25 is not None else BM25Index.from_qdrant(client, collection)
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k

    def dense_search(
        self, vector: Sequence[float], medicament: str | None = None, category: str | None = None
    ) -> list[Candidate]:
        points = self.client.query_points(
            self.collection,
            query=list(vector),
            query_filter=build_filter(medicament, category),
            limit=self.dense_top_k,
            with_payload=True,
        ).points
        return [
            Candidate(id=str(p.id), payload=p.payload or {}, dense_rank=rank, dense_score=float(p.score))
            for rank, p in enumerate(points, start=1)
        ]

    def search(
        self, question: str, medicament: str | None = None, category: str | None = None
    ) -> RetrievalOutput:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        vector = self.embedder.embed([question])[0]
        timings["embed_ms"] = 1000 * (time.perf_counter() - started)

        step = time.perf_counter()
        dense = self.dense_search(vector, medicament, category)
        timings["dense_ms"] = 1000 * (time.perf_counter() - step)

        step = time.perf_counter()
        sparse = self.bm25.search(question, self.sparse_top_k, medicament, category)
        timings["bm25_ms"] = 1000 * (time.perf_counter() - step)

        fused = fuse_candidates(dense, sparse, self.rrf_k)
        timings["retrieval_ms"] = 1000 * (time.perf_counter() - started)
        return RetrievalOutput(dense=dense, sparse=sparse, fused=fused, timings_ms=timings)


def fuse_candidates(
    dense: Sequence[Candidate], sparse: Sequence[Candidate], k: int = RRF_K
) -> list[Candidate]:
    """Fusionne deux listes de candidats par RRF en gardant leurs rangs et scores d'origine."""
    merged: dict[str, Candidate] = {}
    for cand in [*dense, *sparse]:
        current = merged.setdefault(cand.id, Candidate(id=cand.id, payload=cand.payload))
        if cand.dense_rank is not None:
            current.dense_rank, current.dense_score = cand.dense_rank, cand.dense_score
        if cand.bm25_rank is not None:
            current.bm25_rank, current.bm25_score = cand.bm25_rank, cand.bm25_score
    fused = rrf_fuse([[c.id for c in dense], [c.id for c in sparse]], k)
    result = []
    for chunk_id, score in fused:
        merged[chunk_id].rrf_score = score
        result.append(merged[chunk_id])
    return result
