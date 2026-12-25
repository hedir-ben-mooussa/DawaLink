import json

from qdrant_client import QdrantClient, models

from benchmark_chunking import GoldenQuestion
from build_golden_json import build_items, collect_contexts, index_chunks, main


def p(doc_id, num, index, content):
    return {"doc_id": doc_id, "rubrique_num": num, "chunk_index": index, "content": content}


PAYLOADS = [
    p("metformine_rcp", "4.9", 41, "suite du surdosage"),
    p("metformine_rcp", "4.9", 40, "Surdosage : acidose lactique."),
    p("metformine_rcp", "4.4", 12, "Mises en garde"),
    p("metformine_notice", "3", 5, "Si vous avez pris plus"),
]


def question(expected):
    return GoldenQuestion("q028", "Surdosage ?", frozenset(expected), "metformine", "Acidose lactique.")


def test_index_chunks_groups_and_sorts_by_chunk_index():
    chunks = index_chunks(PAYLOADS)
    assert chunks[("metformine_rcp", "4.9")] == ["Surdosage : acidose lactique.", "suite du surdosage"]


def test_collect_contexts_follows_expected_rubriques():
    chunks = index_chunks(PAYLOADS)
    contexts = collect_contexts(question({("metformine_rcp", "4.9"), ("metformine_notice", "3")}), chunks)
    assert contexts == ["Si vous avez pris plus", "Surdosage : acidose lactique.", "suite du surdosage"]
    assert collect_contexts(question({("absent_rcp", "1")}), chunks) == []


def test_build_items_format():
    [item] = build_items([question({("metformine_rcp", "4.4")})], index_chunks(PAYLOADS))
    assert item == {
        "id": "q028",
        "question": "Surdosage ?",
        "medicament": "metformine",
        "ground_truth": "Acidose lactique.",
        "contexts": ["Mises en garde"],
    }


def test_main_writes_json_from_qdrant(tmp_path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps({"id": "q1", "question": "?", "medicament": "metformine", "reponse_attendue": "R",
                    "expected": [{"doc_id": "metformine_rcp", "rubrique_num": "4.9"}]}) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    client.upsert(
        "c", points=[models.PointStruct(id=i, vector=[1.0, 0.0], payload=pl) for i, pl in enumerate(PAYLOADS)]
    )
    out = tmp_path / "out.json"
    code = main(
        ["--golden", str(golden), "--collection", "c", "--output", str(out)], client_factory=lambda: client
    )
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))[0]["contexts"] == [
        "Surdosage : acidose lactique.",
        "suite du surdosage",
    ]
