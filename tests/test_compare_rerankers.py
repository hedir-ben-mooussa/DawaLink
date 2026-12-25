"""compare_rerankers : métriques et tableau avec un faux retriever et de faux cross-encoders."""

import json

from rag_fakes import KeywordModel, StaticRetriever, write_golden

import compare_rerankers
from app.services.reranker import Reranker
from benchmark_chunking import load_golden


class ReverseModel:
    """Cross-encoder simulé qui préfère toujours le dernier candidat."""

    def predict(self, sentences, **kwargs):
        return [float(i) for i in range(len(sentences))]


def test_run_model_without_and_with_reranker(tmp_path):
    questions = load_golden(write_golden(tmp_path / "g.jsonl"))
    retriever = StaticRetriever()
    fused = {q.id: retriever.search(q.question).fused for q in questions}
    base = compare_rerankers.run_model("none", questions, fused, None, 20)
    keyword = compare_rerankers.run_model("kw", questions, fused, Reranker(KeywordModel()), 20)
    reverse = compare_rerankers.run_model("rev", questions, fused, Reranker(ReverseModel()), 20)
    assert base["metrics"]["rerank_ms_mean"] == 0.0 and keyword["metrics"]["rerank_ms_mean"] >= 0.0
    assert base["questions"]["q001"]["first_rank"] == 1
    assert compare_rerankers.rank_changes(base, keyword) == {"improved": [], "degraded": []}
    assert compare_rerankers.rank_changes(base, reverse)["improved"] == ["q002"]
    # fused n'est pas modifié par les rerankers (copies des candidats)
    assert all(c.rerank_score is None for c in fused["q001"])
    table = compare_rerankers.format_table([base, keyword, reverse], 2)
    assert "Hybride RRF (sans reranker)" in table and "+ kw" in table and "rev vs hybride" in table


def test_main_writes_json(monkeypatch, tmp_path):
    from rag_fakes import make_settings

    monkeypatch.setattr(compare_rerankers, "get_settings", make_settings)
    loaded = []
    out = tmp_path / "cmp.json"
    logs: list[str] = []
    argv = ["--golden", str(write_golden(tmp_path / "g.jsonl")), "--models", "none", "fake",
            "--collection", "autre", "--limit", "1", "--output", str(out)]  # fmt: skip
    code = compare_rerankers.main(
        argv,
        retriever_factory=lambda s: loaded.append(s.qdrant_collection_name) or StaticRetriever(),
        loader=lambda name: KeywordModel(),
        log=logs.append,
    )
    assert code == 0 and loaded == ["autre"]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [r["model"] for r in data["results"]] == ["none", "fake"] and data["candidates"] == 20
    assert any("| + fake |" in line for line in logs[-1:] + logs)
