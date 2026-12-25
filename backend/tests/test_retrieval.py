import pytest
from fakes import FakeEmbedder, payload
from qdrant_client import QdrantClient, models

from app.services.retrieval import (
    BM25Index,
    Candidate,
    HybridRetriever,
    build_filter,
    fuse_candidates,
    matches_filter,
    rrf_fuse,
    strip_accents,
    tokenize_fr,
)

# --------------------------------------------------------------------------- RRF


def test_rrf_scores_are_sum_of_reciprocal_ranks():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)


def test_rrf_ranks_document_found_by_both_lists_first():
    # c : 1/63 + 1/61 > b : 2/62 > a : 1/61 (une seule liste)
    assert [doc for doc, _ in rrf_fuse([["a", "b", "c"], ["c", "b", "x"]])] == ["c", "b", "a", "x"]


def test_rrf_ties_keep_first_appearance_order():
    # a (rang 1 liste 1) et z (rang 1 liste 2) ont le même score : a apparaît d'abord
    assert [doc for doc, _ in rrf_fuse([["a"], ["z"]])] == ["a", "z"]


def test_rrf_counts_duplicates_once_and_handles_empty_lists():
    assert rrf_fuse([["a", "a"], []]) == [("a", pytest.approx(1 / 61))]
    assert rrf_fuse([]) == []


def test_rrf_rejects_non_positive_k():
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], k=0)


def test_fuse_candidates_keeps_ranks_from_both_searches():
    dense = [
        Candidate("a", {}, dense_rank=1, dense_score=0.9),
        Candidate("b", {}, dense_rank=2, dense_score=0.8),
    ]
    sparse = [Candidate("b", {}, bm25_rank=1, bm25_score=7.0)]
    fused = fuse_candidates(dense, sparse)
    assert [c.id for c in fused] == ["b", "a"]
    assert (fused[0].dense_rank, fused[0].bm25_rank, fused[0].bm25_score) == (2, 1, 7.0)
    assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)


# --------------------------------------------------------------------------- tokenisation


def test_tokenize_lowercases_strips_accents_and_stopwords():
    assert tokenize_fr("L'ibuprofène est-il autorisé pendant la grossesse ?") == [
        "ibuprofene",
        "autorise",
        "pendant",
        "grossesse",
    ]


def test_tokenize_keeps_numbers_and_drops_single_letters():
    assert tokenize_fr("Dose de 400 mg, rubrique 4.6 : d'après l'AMM") == [
        "dose", "400", "mg", "rubrique", "4", "6", "apres", "amm",
    ]  # fmt: skip


def test_strip_accents():
    assert strip_accents("Oméprazole, éàüç") == "Omeprazole, eauc"


def test_tokenize_empty_text():
    assert tokenize_fr("") == []
    assert tokenize_fr("le la de ?") == []


# --------------------------------------------------------------------------- BM25

CHUNKS = [
    ("1", payload("metformine_rcp", "4.9 Surdosage", "Un surdosage peut entraîner une acidose lactique.")),
    (
        "2",
        payload(
            "metformine_rcp", "4.4 Mises en garde", "Risque d'acidose lactique chez l'insuffisant rénal."
        ),
    ),
    ("3", payload("metformine_notice", "3 Comment prendre", "Prenez le comprimé au cours du repas.")),
    ("4", payload("omeprazole_rcp", "4.3 Contre-indications", "Hypersensibilité à l'oméprazole.")),
    ("5", payload("omeprazole_rcp", "4.2 Posologie", "20 mg une fois par jour.")),
]


def test_bm25_ranks_rubrique_title_match_first():
    results = BM25Index(CHUNKS).search("surdosage de metformine", top_k=5)
    assert results[0].id == "1"
    assert [c.bm25_rank for c in results] == list(range(1, len(results) + 1))


def test_bm25_applies_medicament_and_category_filters():
    index = BM25Index(CHUNKS)
    assert {
        c.payload["medicament"] for c in index.search("acidose omeprazole", 5, medicament="omeprazole")
    } == {"omeprazole"}
    assert [c.id for c in index.search("comprime repas acidose", 5, category="notice")] == ["3"]


def test_bm25_returns_nothing_without_matching_terms():
    index = BM25Index(CHUNKS)
    assert index.search("le la ?", 5) == []
    assert index.search("paracetamol", 5) == []


def test_bm25_needs_at_least_one_chunk():
    with pytest.raises(ValueError):
        BM25Index([])


def test_matches_filter_is_case_insensitive():
    assert matches_filter({"medicament": "omeprazole", "category": "rcp"}, "OMEPRAZOLE", "rcp")
    assert not matches_filter({"medicament": "omeprazole"}, "metformine", None)


def test_build_filter():
    assert build_filter() is None
    f = build_filter("Ibuprofene", "rcp")
    assert [(c.key, c.match.value) for c in f.must] == [("medicament", "ibuprofene"), ("category", "rcp")]


# --------------------------------------------------------------------------- hybride (Qdrant en mémoire)


@pytest.fixture
def memory_client():
    client = QdrantClient(":memory:")
    client.create_collection(
        "test", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
    )
    embedder = FakeEmbedder()
    client.upsert(
        "test",
        points=[
            models.PointStruct(
                id=int(i), vector=embedder.embed([p["rubrique"] + " " + p["content"]])[0], payload=p
            )
            for i, p in CHUNKS
        ],
    )
    return client


def test_bm25_from_qdrant_reads_whole_collection(memory_client):
    assert len(BM25Index.from_qdrant(memory_client, "test")) == len(CHUNKS)


def test_hybrid_search_fuses_dense_and_bm25(memory_client):
    retriever = HybridRetriever(memory_client, "test", FakeEmbedder(), dense_top_k=3, sparse_top_k=3)
    out = retriever.search("surdosage metformine", medicament="metformine")
    assert out.fused[0].payload["rubrique_num"] == "4.9"
    assert out.fused[0].dense_rank == 1 and out.fused[0].bm25_rank == 1
    assert all(c.payload["medicament"] == "metformine" for c in out.fused)
    assert {"embed_ms", "dense_ms", "bm25_ms", "retrieval_ms"} <= set(out.timings_ms)
