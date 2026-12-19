import json
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

import benchmark_chunking as bench
from benchmark_chunking import load_golden, mrr, recall_at_k

# Qdrant local (":memory:") ignore les index de payload et le signale : attendu ici.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

EXAMPLE = Path(__file__).parent / "golden_example.jsonl"

# Trois questions calculées à la main : trouvée au rang 1, au rang 3, pas trouvée.
FOUND_AT_1 = [True, False, False, False, False]
FOUND_AT_3 = [False, False, True, False, False]
NOT_FOUND = [False, False, False, False, False]
CASES = [FOUND_AT_1, FOUND_AT_3, NOT_FOUND]


# --------------------------------------------------------------------------- métriques


def test_recall_at_k_by_hand():
    assert recall_at_k(CASES, 1) == pytest.approx(1 / 3)
    assert recall_at_k(CASES, 3) == pytest.approx(2 / 3)
    assert recall_at_k(CASES, 5) == pytest.approx(2 / 3)


def test_recall_single_cases():
    assert recall_at_k([FOUND_AT_1], 1) == 1.0
    assert recall_at_k([FOUND_AT_3], 2) == 0.0
    assert recall_at_k([FOUND_AT_3], 3) == 1.0
    assert recall_at_k([NOT_FOUND], 5) == 0.0


def test_mrr_by_hand():
    assert mrr([FOUND_AT_1]) == 1.0
    assert mrr([FOUND_AT_3]) == pytest.approx(1 / 3)
    assert mrr([NOT_FOUND]) == 0.0
    assert mrr(CASES) == pytest.approx((1 + 1 / 3 + 0) / 3)


def test_metrics_on_empty_input():
    assert recall_at_k([], 5) == 0.0
    assert mrr([]) == 0.0


def test_relevance_compares_doc_and_rubrique_not_chunk():
    expected = frozenset({("ibuprofene_rcp", "4.6")})
    assert bench.is_relevant({"doc_id": "ibuprofene_rcp", "rubrique_num": "4.6", "chunk_id": "x"}, expected)
    assert not bench.is_relevant({"doc_id": "ibuprofene_rcp", "rubrique_num": "4.4"}, expected)
    assert not bench.is_relevant({"doc_id": "ibuprofene_notice", "rubrique_num": "4.6"}, expected)


# --------------------------------------------------------------------------- Golden Dataset


def test_example_file_is_valid():
    questions = load_golden(EXAMPLE)
    assert len(questions) == 4
    first = questions[0]
    assert first.id == "ex001"
    assert first.medicament == "ibuprofene"
    assert first.expected == frozenset({("ibuprofene_rcp", "4.6")})
    assert len(questions[1].expected) == 2


def test_load_golden_normalizes_and_skips_blank_lines(tmp_path):
    path = tmp_path / "g.jsonl"
    line = {"id": 7, "question": "Q ?", "expected": [{"doc_id": "Metformine_RCP", "rubrique_num": "4.3."}]}
    path.write_text("\n" + json.dumps(line) + "\n\n", encoding="utf-8")
    [question] = load_golden(path)
    assert question.id == "7"
    assert question.medicament is None
    assert question.expected == frozenset({("metformine_rcp", "4.3")})


@pytest.mark.parametrize(
    "bad_line",
    [
        "{pas du json",
        json.dumps({"id": "q1", "question": "Q ?"}),  # expected manquant
        json.dumps({"id": "q1", "question": "Q ?", "expected": []}),
        json.dumps({"id": "q1", "question": "Q ?", "expected": [{"doc_id": "x"}]}),
    ],
)
def test_load_golden_reports_bad_line_number(tmp_path, bad_line):
    path = tmp_path / "g.jsonl"
    ok = json.dumps({"id": "q0", "question": "Q ?", "expected": [{"doc_id": "a_rcp", "rubrique_num": "1"}]})
    path.write_text(ok + "\n" + bad_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ligne 2"):
        load_golden(path)


# --------------------------------------------------------------------------- benchmark complet

QUERY = [1.0, 0.0, 0.0, 0.0]
# Rang attendu pour la requête QUERY : 4.6, 4.4, 4.3, 4.2, 4.1 ; un point d'un autre médicament en tête.
RANKED = [
    ("4.6", [0.99, 0.1, 0, 0]),
    ("4.4", [0.9, 0.3, 0, 0]),
    ("4.3", [0.8, 0.5, 0, 0]),
    ("4.2", [0.6, 0.7, 0, 0]),
    ("4.1", [0.3, 0.9, 0, 0]),
]


class FakeEmbedder:
    dimension = 4

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [QUERY for _ in texts]


@pytest.fixture
def client() -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        "dawalink_notices", vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE)
    )
    points = [
        models.PointStruct(
            id=i,
            vector=vector,
            payload={"doc_id": "ibuprofene_rcp", "medicament": "ibuprofene", "rubrique_num": num},
        )
        for i, (num, vector) in enumerate(RANKED, start=1)
    ]
    # Même vecteur que la requête mais autre médicament : écarté par le filtre medicament.
    points.append(
        models.PointStruct(
            id=99,
            vector=QUERY,
            payload={"doc_id": "paracetamol_rcp", "medicament": "paracetamol", "rubrique_num": "4.6"},
        )
    )
    qdrant.upsert("dawalink_notices", points=points)
    return qdrant


@pytest.fixture
def golden(tmp_path) -> Path:
    rows = [
        ("rang1", "ibuprofene_rcp", "4.6"),
        ("rang3", "ibuprofene_rcp", "4.3"),
        ("absente", "ibuprofene_rcp", "9.9"),
    ]
    path = tmp_path / "golden.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": qid,
                    "question": f"Question {qid} ?",
                    "medicament": "ibuprofene",
                    "expected": [{"doc_id": doc, "rubrique_num": num}],
                }
            )
            for qid, doc, num in rows
        ),
        encoding="utf-8",
    )
    return path


def run_benchmark(client, golden, collections="dawalink_notices,absente"):
    embedder = FakeEmbedder()
    logs: list[str] = []
    args = bench.parse_args(["--golden", str(golden), "--collections", collections])
    report = bench.run(
        args, embedder_loader=lambda _name: embedder, client_factory=lambda: client, log=logs.append
    )
    return report, logs, embedder


def test_benchmark_metrics_and_missing_collection(client, golden):
    report, logs, embedder = run_benchmark(client, golden)

    assert report.missing == ["absente"]
    assert any("absente" in line for line in logs)
    assert embedder.calls == 1  # questions encodées une seule fois

    [result] = report.results
    assert result.collection == "dawalink_notices"
    assert result.setting == "512 / 64"
    assert result.points == 6
    assert result.recall[1] == pytest.approx(1 / 3)
    assert result.recall[3] == pytest.approx(2 / 3)
    assert result.recall[5] == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx(4 / 9)
    assert [q.id for q, _found in result.missed] == ["absente"]
    assert result.avg_search_ms >= 0


def test_only_missing_collections_does_not_crash(client, golden):
    report, logs, embedder = run_benchmark(client, golden, collections="x,y")
    assert report.results == []
    assert report.missing == ["x", "y"]
    assert embedder.calls == 0


def test_markdown_report_written_to_tmp_path(client, golden, tmp_path):
    report, _logs, _embedder = run_benchmark(client, golden)
    output = bench.write_report(report, tmp_path / "out" / "benchmark.md")

    text = output.read_text(encoding="utf-8")
    assert text.startswith("# Benchmark du chunking")
    assert "3 questions" in text
    assert "| dawalink_notices | 512 / 64 | 6 | 33.3 % | 66.7 % | 66.7 % | 0.444 |" in text
    assert "Recall@5 ≥ 80 %" in text
    assert "| non |" in text  # 66,7 % < 80 %
    assert "absente" in text  # collection ignorée et question ratée
    assert "| absente | Question absente ? | ibuprofene_rcp 9.9 | ibuprofene_rcp 4.6" in text
    assert "dawalink_notices" in bench.format_table(report)


def test_top_k_below_5_is_rejected():
    with pytest.raises(SystemExit):
        bench.parse_args(["--top-k", "3"])


def test_default_collections():
    assert bench.parse_args([]).collections == [
        "dawalink_notices",
        "dawalink_notices_256",
        "dawalink_notices_1024",
    ]
