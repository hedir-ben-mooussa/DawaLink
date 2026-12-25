"""Points d'entrée des scripts (POC, aperçu du découpage, cas limites des CLI), sans modèle ni réseau."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models
from rag_fakes import StreamingLLM, fake_engine, make_settings, write_golden

import benchmark_chunking as bench
import build_golden_json
import check_golden
import chunking
import preview_chunks
import rag_hybrid_poc
import search_test

# --------------------------------------------------------------------------- rag_hybrid_poc


@pytest.fixture
def poc(monkeypatch):
    """POC branché sur le faux moteur : renvoie la liste des réglages chargés (collection, avec LLM)."""
    loaded: list[tuple[str, bool]] = []
    state = {"llm": StreamingLLM()}

    def from_settings(settings, with_llm):
        loaded.append((settings.qdrant_collection_name, with_llm))
        return fake_engine(state["llm"])

    monkeypatch.setattr(rag_hybrid_poc, "get_settings", make_settings)
    monkeypatch.setattr(rag_hybrid_poc.RAGEngine, "from_settings", staticmethod(from_settings))
    return SimpleNamespace(loaded=loaded, state=state)


def test_poc_golden_question_side_by_side_without_llm(poc, tmp_path):
    logs: list[str] = []
    argv = [
        "--id",
        "q001",
        "--golden",
        str(write_golden(tmp_path / "g.jsonl")),
        "--no-llm",
        "--collection",
        "c2",
    ]
    assert rag_hybrid_poc.main(argv, log=logs.append) == 0
    text = "\n".join(logs)
    assert poc.loaded == [("c2", False)]
    assert "Attendu  : metformine_rcp 4.9" in text and "medicament=metformine | collection c2" in text
    assert "✓ metformine_rcp 4.9" in text  # rubrique attendue marquée
    assert "Première rubrique attendue : dense rang 2 | RRF rang 1 | reranker rang 1" in text


def test_poc_free_question_streams_the_answer(poc, capsys):
    logs: list[str] = []
    assert rag_hybrid_poc.main(["Surdosage ?", "--medicament", "metformine"], log=logs.append) == 0
    assert "Hémodialyse [1]." in capsys.readouterr().out  # tokens affichés au fil de l'eau
    assert any(line.startswith("Latences : retrieval") for line in logs)
    assert not any("Attendu" in line for line in logs)


def test_poc_generation_error_returns_2(poc):
    poc.state["llm"] = StreamingLLM(fail=RuntimeError("HTTP 402 : abonnement"))
    logs: list[str] = []
    assert rag_hybrid_poc.main(["Surdosage ?"], log=logs.append) == 2
    assert "ERREUR génération : RuntimeError: HTTP 402" in logs[-1]


def test_poc_unknown_id_and_missing_question(poc, tmp_path, capsys):
    logs: list[str] = []
    assert (
        rag_hybrid_poc.main(
            ["--id", "q999", "--golden", str(write_golden(tmp_path / "g.jsonl"))], log=logs.append
        )
        == 1
    )
    assert "q999 absente" in logs[0] and poc.loaded == []
    with pytest.raises(SystemExit):
        rag_hybrid_poc.parse_args([])
    assert "--id" in capsys.readouterr().err


def test_poc_describe_without_score_or_expected():
    cand = fake_engine().retriever.search("q").dense[0]
    assert rag_hybrid_poc.describe(cand, None, None) == "metformine_rcp 4.4 p.5   -  "


# --------------------------------------------------------------------------- preview_chunks

PAGES = [
    [("text", "4.2. Posologie et mode d'administration\nAdulte : 1 comprimé toutes les 6 heures.")],
    [("table", "| Poids | Dose |\n|---|---|\n| 20 kg | 300 mg |")],
]


def test_preview_in_characters(capsys):
    logs: list[str] = []
    code = preview_chunks.main(
        ["paracetamol_rcp.pdf", "--chars", "--chunk-size", "200", "--chunk-overlap", "0"],
        extractor=lambda _p: PAGES,
        log=logs.append,
    )
    text = "\n".join(logs)
    assert code == 0
    assert "paracetamol_rcp.pdf : 2 pages, 2 chunks, 1 tableaux" in text
    assert "[TABLEAU]" in text and "4.2 Posologie et mode d'administration" in text


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split()


def test_preview_in_tokens_uses_the_model_tokenizer(monkeypatch):
    # build_splitter(tokenizer) exige un tokenizer transformers : remplacé ici par le découpeur en caractères.
    monkeypatch.setattr(
        preview_chunks,
        "build_splitter",
        lambda size, overlap, tok=None: chunking.build_splitter(size, overlap),
    )
    loaded: list[str] = []
    logs: list[str] = []

    def loader(name):
        loaded.append(name)
        return WordTokenizer()

    long_text = [[("text", "4.9. Surdosage\n" + "Hémodialyse en urgence. " * 60)]]
    assert (
        preview_chunks.main(
            ["x_rcp.pdf", "--chunk-size", "1000", "--chunk-overlap", "0"],
            tokenizer_loader=loader,
            extractor=lambda _p: long_text,
            log=logs.append,
        )
        == 0
    )
    assert loaded == [preview_chunks.config.EMBEDDING_MODEL_NAME]
    assert any(line.endswith("…") for line in logs)  # aperçu tronqué à 400 caractères
    assert any(line.startswith("Taille : min") for line in logs)


def test_preview_empty_document():
    logs: list[str] = []
    assert preview_chunks.main(["vide_rcp.pdf", "--chars"], extractor=lambda _p: [[]], log=logs.append) == 0
    assert "vide_rcp.pdf : 1 pages, 0 chunks, 0 tableaux" in logs[-2] and logs[-1] == "Chunks par rubrique :"


# --------------------------------------------------------------------------- cas limites des autres CLI


def test_benchmark_empty_golden_and_main(monkeypatch, tmp_path, capsys):
    empty = tmp_path / "vide.jsonl"
    empty.write_text("\n", encoding="utf-8")
    logs: list[str] = []
    report = bench.run(
        bench.parse_args(["--golden", str(empty)]),
        client_factory=lambda: pytest.fail("Qdrant"),
        log=logs.append,
    )
    assert report.results == [] and "Golden Dataset vide" in logs[0]

    monkeypatch.setattr(bench, "run", lambda args: report)
    assert bench.main(["--golden", str(empty)]) == 1
    assert "rien n'est écrit" in capsys.readouterr().out


def test_benchmark_main_writes_report_and_lists_no_missed_question(monkeypatch, tmp_path, capsys):
    result = bench.CollectionResult("dawalink_notices", "512 / 64", 10, {1: 1.0, 3: 1.0, 5: 1.0}, 1.0, 2.0)
    report = bench.BenchmarkReport(golden="g.jsonl", n_questions=1, top_k=5, results=[result])
    monkeypatch.setattr(bench, "run", lambda args: report)
    out = tmp_path / "bench.md"
    assert bench.main(["--output", str(out)]) == 0
    assert "Aucune : toutes les questions" in out.read_text(encoding="utf-8")
    assert "Rapport écrit" in capsys.readouterr().out


def test_benchmark_rejects_empty_collections(capsys):
    with pytest.raises(SystemExit):
        bench.parse_args(["--collections", " , "])
    assert "--collections est vide" in capsys.readouterr().err


def _qdrant_with(payloads: list[dict]) -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection("c", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    client.upsert(
        "c", points=[models.PointStruct(id=i, vector=[1.0, 0.0], payload=p) for i, p in enumerate(payloads)]
    )
    return client


def test_build_golden_json_missing_collection_or_context(tmp_path, capsys):
    golden = write_golden(tmp_path / "g.jsonl")
    client = _qdrant_with(
        [{"doc_id": "metformine_rcp", "rubrique_num": "4.9", "chunk_index": 0, "content": "x"}]
    )
    assert (
        build_golden_json.main(
            ["--golden", str(golden), "--collection", "absente"], client_factory=lambda: client
        )
        == 1
    )
    assert "Collection absente" in capsys.readouterr().out
    out = tmp_path / "out.json"
    code = build_golden_json.main(
        ["--golden", str(golden), "--collection", "c", "--output", str(out)], client_factory=lambda: client
    )
    assert code == 1  # q002 attend 4.4, absente de la collection
    assert "Sans context (rubrique attendue introuvable) : q002" in capsys.readouterr().out
    assert [item["id"] for item in json.loads(out.read_text(encoding="utf-8"))] == ["q001", "q002"]


def test_check_golden_distribution_skips_unreadable_lines():
    lines = [
        "pas du json",
        json.dumps({"id": "q1"}),
        json.dumps({"medicament": "x", "expected": []}),
        json.dumps({"medicament": "Paracetamol", "expected": [{"doc_id": "paracetamol_notice"}]}),
    ]
    assert check_golden.distribution(lines) == {"paracetamol": {"notice": 1}}


def test_rubrique_number_of_unnumbered_title():
    assert chunking._number("Annexe sans numéro") == (0,)
    assert chunking._number("4.6 Fertilité") == (4, 6)


def test_search_test_rejects_top_k_below_one_and_reports_no_result(capsys):
    with pytest.raises(SystemExit):
        search_test.parse_args(["q", "--top-k", "0"])
    assert "--top-k" in capsys.readouterr().err

    client = QdrantClient(":memory:")
    client.create_collection(
        "vide", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    logs: list[str] = []
    code = search_test.main(
        ["q", "--collection", "vide"],
        embedder_loader=lambda _n: SimpleNamespace(embed=lambda t: [[1.0, 0.0]]),
        client_factory=lambda: client,
        log=logs.append,
    )
    assert code == 0 and logs[-1] == "Aucun résultat."


def test_parse_paths_are_relative_to_repository():
    assert Path(bench.DEFAULT_GOLDEN) == Path("data/golden/golden_dataset.jsonl")
