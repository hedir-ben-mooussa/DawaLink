import json
import sys
from types import SimpleNamespace

import pytest
from rag_fakes import StreamingLLM, fake_engine, make_settings, write_golden

import evaluate_rag
from app.services.retrieval import Candidate
from benchmark_chunking import GoldenQuestion, load_golden
from evaluate_rag import (
    EngineRagasEmbeddings,
    EvalConfig,
    build_ragas_metrics,
    evaluate,
    first_rank,
    format_tables,
    is_quota_error,
    rank_changes,
    relevances,
    retrieval_metrics,
    select_questions,
    summarize,
    with_retries,
)


class HTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def test_relevances_and_first_rank():
    cands = [
        Candidate("a", {"doc_id": "x_rcp", "rubrique_num": "4.4"}),
        Candidate("b", {"doc_id": "x_rcp", "rubrique_num": "4.9"}),
    ]
    hits = relevances(cands, frozenset({("x_rcp", "4.9")}))
    assert hits == [False, True]
    assert first_rank(hits) == 2
    assert first_rank([False]) is None


def test_retrieval_metrics():
    m = retrieval_metrics([[True, False], [False, True], [False, False]])
    assert m["recall@1"] == pytest.approx(1 / 3)
    assert m["recall@3"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 0.5) / 3)


def test_summarize_ignores_none_and_computes_p95():
    s = summarize([None, *range(1, 21)])
    assert s["n"] == 20 and s["mean"] == pytest.approx(10.5) and s["p95"] == 19
    assert summarize([None])["mean"] is None


def test_rank_changes_between_rrf_and_reranker():
    rows = [
        {"id": "q1", "first_rank": {"hybrid_rrf": None, "hybrid_rerank": 2}},
        {"id": "q2", "first_rank": {"hybrid_rrf": 1, "hybrid_rerank": 3}},
        {"id": "q3", "first_rank": {"hybrid_rrf": 1, "hybrid_rerank": 1}},
    ]
    changes = rank_changes(rows)
    assert [r["id"] for r in changes["improved"]] == ["q1"]
    assert [r["id"] for r in changes["degraded"]] == ["q2"]


def test_is_quota_error():
    assert is_quota_error(HTTPError(429))
    assert is_quota_error(Exception("Rate limit exceeded"))
    assert not is_quota_error(HTTPError(500))


async def test_with_retries_pauses_on_quota_then_succeeds():
    calls, pauses = [], []

    async def call():
        calls.append(1)
        if len(calls) < 3:
            raise HTTPError(429)
        return "ok"

    async def fake_sleep(seconds):
        pauses.append(seconds)

    assert await with_retries(call, base_pause=2, sleep=fake_sleep, log=lambda s: None) == "ok"
    assert pauses == [2, 4]


async def test_with_retries_reraises_other_errors_and_exhausted_quota():
    async def boom():
        raise HTTPError(500)

    async def quota():
        raise HTTPError(429)

    async def no_sleep(_):
        return None

    with pytest.raises(HTTPError):
        await with_retries(boom, sleep=no_sleep, log=lambda s: None)
    with pytest.raises(HTTPError):
        await with_retries(quota, retries=2, sleep=no_sleep, log=lambda s: None)


def test_select_questions_balances_medicaments():
    qs = [
        GoldenQuestion(f"q{i:02d}", "?", frozenset({("x", "1")}), med)
        for i, med in enumerate(["a", "a", "a", "b", "b", "c"])
    ]
    selected = select_questions(qs, 4)
    assert [q.medicament for q in selected].count("a") == 2
    assert {q.medicament for q in selected} == {"a", "b", "c"}
    assert select_questions(qs, None) == qs


def test_format_tables_contains_modes():
    from evaluate_rag import EvalReport

    metrics = {"recall@1": 0.5, "recall@3": 0.8, "recall@5": 0.9, "mrr": 0.7}
    retrieval = dict.fromkeys(("dense", "hybrid_rrf", "hybrid_rerank"), metrics)
    report = EvalReport(
        settings={}, n_questions=2, retrieval=retrieval, latencies={"retrieval_ms": summarize([10.0])}
    )
    text = format_tables(report)
    assert "Hybride + reranker" in text and "90.0%" in text


# ------------------------------------------------------------- évaluation de bout en bout (faux moteur)


def _ragas_modules(monkeypatch, scores=None, fail=()):
    """Faux modules openai et ragas : ni installation de ragas, ni appel au juge."""
    scores = scores or {}

    class Metric:
        def __init__(self, llm=None, embeddings=None):
            self.llm, self.embeddings = llm, embeddings
            self.name = type(self).__name__

        async def ascore(self, **kwargs):
            if self.name in fail:
                raise ValueError("juge indisponible")
            return SimpleNamespace(value=scores.get(self.name, 0.8))

    metrics = {
        name: type(name, (Metric,), {})
        for name in ("Faithfulness", "AnswerRelevancy", "ContextPrecision", "ContextRecall")
    }

    class BaseRagasEmbedding:
        def __init__(self):
            pass

    modules = {
        "openai": SimpleNamespace(AsyncOpenAI=lambda **kw: SimpleNamespace(**kw)),
        "ragas": SimpleNamespace(),
        "ragas.llms": SimpleNamespace(llm_factory=lambda model, **kw: ("juge", model, kw["client"].base_url)),
        "ragas.metrics": SimpleNamespace(),
        "ragas.metrics.collections": SimpleNamespace(**metrics),
        "ragas.embeddings": SimpleNamespace(BaseRagasEmbedding=BaseRagasEmbedding),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


async def test_evaluate_retrieval_generation_and_ragas(monkeypatch, tmp_path):
    _ragas_modules(monkeypatch, scores={"Faithfulness": 1.0}, fail=("ContextRecall",))
    questions = load_golden(write_golden(tmp_path / "g.jsonl"))
    logs: list[str] = []
    report = await evaluate(fake_engine(), make_settings(), questions, EvalConfig(pause=0), log=logs.append)

    assert report.n_questions == 2 and report.settings["collection"] == "test_collection"
    # q001 attend 4.9 : rang 2 en dense, rang 1 après RRF (BM25) et après reranker ; q002 attend 4.4.
    assert report.rows[0]["first_rank"] == {"dense": 2, "hybrid_rrf": 1, "hybrid_rerank": 1}
    assert report.retrieval["hybrid_rerank"]["recall@1"] == 0.5
    assert report.changes == {"improved": [], "degraded": []}
    assert report.latencies["embed_ms"]["mean"] == 5.0 and report.latencies["e2e_total_ms"]["n"] == 2
    sample = report.generation[0]
    assert sample["answer"] == "Hémodialyse [1]." and sample["citations"][0].startswith(
        "[1] metformine_rcp 4.9"
    )
    assert (
        sample["ragas"]["scores"]["faithfulness"] == 1.0
        and sample["ragas"]["scores"]["context_recall"] is None
    )
    assert "juge indisponible" in sample["ragas"]["errors"]["context_recall"]
    assert report.ragas["faithfulness"]["mean"] == 1.0 and report.ragas["context_recall"]["n"] == 0
    assert "Ragas" in format_tables(report)


async def test_evaluate_skips_ragas_when_generation_fails(tmp_path):
    questions = load_golden(write_golden(tmp_path / "g.jsonl"))
    engine = fake_engine(StreamingLLM(fail=RuntimeError("HTTP 402")))
    logs: list[str] = []
    report = await evaluate(engine, make_settings(), questions, EvalConfig(pause=0, limit=1), log=logs.append)
    assert report.generation == [{"id": "q001", "error": "RuntimeError: HTTP 402"}]
    assert report.ragas == {} and "e2e_ttft_ms" in report.latencies


async def test_evaluate_retrieval_only_and_skip_ragas(tmp_path):
    questions = load_golden(write_golden(tmp_path / "g.jsonl"))
    retrieval_only = await evaluate(
        fake_engine(), make_settings(), questions, EvalConfig(skip_generation=True), log=lambda _m: None
    )
    assert retrieval_only.generation == [] and retrieval_only.retrieval
    no_ragas = await evaluate(
        fake_engine(), make_settings(), questions, EvalConfig(pause=0, skip_ragas=True), log=lambda _m: None
    )
    assert len(no_ragas.generation) == 2 and no_ragas.ragas == {}


def test_build_ragas_metrics_uses_mistral_as_judge(monkeypatch):
    _ragas_modules(monkeypatch)
    metrics = build_ragas_metrics(make_settings(), FakeVectors(), "mistral-large-latest")
    assert set(metrics) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}
    assert metrics["faithfulness"].llm == ("juge", "mistral-large-latest", "https://api.mistral.ai/v1")
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        build_ragas_metrics(make_settings().model_copy(update={"mistral_api_key": None}), FakeVectors(), "m")


class FakeVectors:
    def embed(self, texts):
        return [[float(len(t))] for t in texts]


async def test_ragas_embeddings_adapter_reuses_engine_embedder(monkeypatch):
    _ragas_modules(monkeypatch)
    adapter = EngineRagasEmbeddings(FakeVectors())
    assert adapter.embed_text("abc") == [3.0] and await adapter.aembed_text("ab") == [2.0]
    assert adapter.embed_texts(["a"]) == [[1.0]] and await adapter.aembed_texts(["abcd"]) == [[4.0]]


async def test_ragas_needs_an_engine_embedder(monkeypatch, tmp_path):
    _ragas_modules(monkeypatch)
    engine = fake_engine()
    engine.retriever.embedder = None
    questions = load_golden(write_golden(tmp_path / "g.jsonl"))
    with pytest.raises(RuntimeError, match="embeddings"):
        await evaluate(engine, make_settings(), questions, EvalConfig(pause=0), log=lambda _m: None)


def test_main_writes_json_report(monkeypatch, tmp_path, capsys):
    loaded = []
    monkeypatch.setattr(evaluate_rag, "get_settings", make_settings)
    monkeypatch.setattr(
        evaluate_rag.RAGEngine,
        "from_settings",
        staticmethod(
            lambda s, with_llm: loaded.append((s.qdrant_collection_name, with_llm)) or fake_engine()
        ),
    )
    out = tmp_path / "eval.json"
    argv = [
        "--golden",
        str(write_golden(tmp_path / "g.jsonl")),
        "--retrieval-only",
        "--collection",
        "autre",
        "--output",
        str(out),
    ]
    assert evaluate_rag.main(argv) == 0
    assert loaded == [("autre", False)]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["n_questions"] == 2 and data["generation"] == []
    assert "Hybride RRF" in capsys.readouterr().out


def test_parse_args_rejects_limit_below_one(capsys):
    with pytest.raises(SystemExit):
        evaluate_rag.parse_args(["--limit", "0"])
    assert "--limit" in capsys.readouterr().err


async def test_with_retries_without_any_attempt_is_a_programming_error():
    async def call():
        return "jamais appelé"

    with pytest.raises(AssertionError, match="inaccessible"):
        await with_retries(call, retries=-1)
