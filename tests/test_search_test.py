import pytest
from qdrant_client import QdrantClient, models

import search_test
from search_test import build_filter, format_result, search

COLLECTION = "test_search"

# Qdrant local (":memory:") ignore les index de payload et le signale : attendu ici.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

# Vecteurs choisis à la main : leur score Cosine avec QUERY décroît de 1 à 5.
QUERY = [1.0, 0.0, 0.0, 0.0]
POINTS = [
    (1, [1.0, 0.0, 0.0, 0.0], "ibuprofene", "rcp", "4.6 Fertilité, grossesse et allaitement"),
    (2, [0.9, 0.1, 0.0, 0.0], "ibuprofene", "notice", "2 QUELLES SONT LES INFORMATIONS"),
    (3, [0.8, 0.3, 0.0, 0.0], "paracetamol", "rcp", "4.2 Posologie"),
    (4, [0.6, 0.6, 0.0, 0.0], "ibuprofene", "rcp", "4.3 Contre-indications"),
    (5, [0.1, 0.9, 0.0, 0.0], "paracetamol", "notice", "3 COMMENT PRENDRE"),
]


class FakeEmbedder:
    dimension = 4

    def embed(self, texts):
        return [QUERY for _ in texts]


@pytest.fixture
def client() -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE)
    )
    qdrant.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=pid,
                vector=vector,
                payload={
                    "doc_id": f"{med}_{cat}",
                    "medicament": med,
                    "category": cat,
                    "rubrique": rub,
                    "rubrique_num": rub.split(" ", 1)[0],
                    "page": pid,
                    "content": f"Contenu du point {pid}. " * 20,
                },
            )
            for pid, vector, med, cat, rub in POINTS
        ],
    )
    return qdrant


def test_results_are_sorted_by_score_and_limited_to_top_k(client):
    results = search(client, COLLECTION, QUERY, top_k=3)
    assert [p.id for p in results] == [1, 2, 3]
    scores = [p.score for p in results]
    assert scores == sorted(scores, reverse=True)


def test_top_k_larger_than_collection_returns_everything(client):
    assert len(search(client, COLLECTION, QUERY, top_k=50)) == len(POINTS)


def test_filter_on_medicament(client):
    results = search(client, COLLECTION, QUERY, top_k=5, medicament="ibuprofene")
    assert [p.id for p in results] == [1, 2, 4]
    assert {p.payload["medicament"] for p in results} == {"ibuprofene"}


def test_filter_on_category(client):
    results = search(client, COLLECTION, QUERY, top_k=5, category="notice")
    assert [p.id for p in results] == [2, 5]


def test_filters_combine_and_ignore_case(client):
    results = search(client, COLLECTION, QUERY, top_k=5, medicament="IBUPROFENE", category="rcp")
    assert [p.id for p in results] == [1, 4]


def test_no_filter_when_none_given():
    assert build_filter() is None
    assert len(build_filter("ibuprofene", "rcp").must) == 2


def test_format_result_shows_fields_and_150_chars(client):
    point = search(client, COLLECTION, QUERY, top_k=1)[0]
    line = format_result(1, point)
    for expected in ("ibuprofene_rcp", "rcp", "4.6 Fertilité", "p.1", "score=1.0000"):
        assert expected in line
    snippet = line.split("\n", 1)[1].strip()
    assert len(snippet) == search_test.SNIPPET_CHARS


def test_main_prints_ranked_results(client):
    logs: list[str] = []
    code = search_test.main(
        ["question ?", "--collection", COLLECTION, "--top-k", "2", "--medicament", "paracetamol"],
        embedder_loader=lambda _name: FakeEmbedder(),
        client_factory=lambda: client,
        log=logs.append,
    )
    assert code == 0
    ranked = [line.split("\n", 1)[0] for line in logs if line.lstrip()[:2].rstrip(".").isdigit()]
    assert [line.split(".", 1)[0].strip() for line in ranked] == ["1", "2"]
    assert all("paracetamol" in line for line in ranked)
    assert "medicament=paracetamol" in logs[1]


def test_main_reports_missing_collection_without_loading_model(client):
    def boom(_name):
        raise AssertionError("le modèle ne doit pas être chargé")

    logs: list[str] = []
    code = search_test.main(
        ["question ?", "--collection", "absente"],
        embedder_loader=boom,
        client_factory=lambda: client,
        log=logs.append,
    )
    assert code == 1
    assert "absente" in logs[0]


def test_default_collection_comes_from_config():
    assert search_test.parse_args(["q"]).collection == search_test.config.COLLECTION_NAME
