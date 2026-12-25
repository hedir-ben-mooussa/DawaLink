import pytest

from app.services.retrieval import Candidate
from benchmark_chunking import GoldenQuestion
from evaluate_rag import (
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
    cands = [Candidate("a", {"doc_id": "x_rcp", "rubrique_num": "4.4"}),
             Candidate("b", {"doc_id": "x_rcp", "rubrique_num": "4.9"})]  # fmt: skip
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
    qs = [GoldenQuestion(f"q{i:02d}", "?", frozenset({("x", "1")}), med) for i, med in
          enumerate(["a", "a", "a", "b", "b", "c"])]  # fmt: skip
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
