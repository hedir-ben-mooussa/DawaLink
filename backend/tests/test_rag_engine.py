import pytest
from fakes import FakeLLM, FakeRetriever, KeywordCrossEncoder, payload

from app.services.llm import REFUSAL
from app.services.rag_engine import RAGEngine
from app.services.reranker import Reranker
from app.services.retrieval import Candidate


def fused():
    return [
        Candidate(
            "a", payload("metformine_rcp", "4.4 Mises en garde", "acidose lactique", 5), rrf_score=0.03
        ),
        Candidate(
            "b", payload("metformine_rcp", "4.9 Surdosage", "surdosage : hémodialyse", 9), rrf_score=0.02
        ),
        Candidate("c", payload("metformine_notice", "3 Comment prendre", "si vous avez pris plus", 3)),
    ]


def engine(candidates=None, llm=None, **kwargs):
    return RAGEngine(
        FakeRetriever(fused() if candidates is None else candidates),
        Reranker(KeywordCrossEncoder("surdosage")),
        llm if llm is not None else FakeLLM(),
        final_top_k=kwargs.pop("final_top_k", 2),
        **kwargs,
    )


def test_retrieve_returns_reranked_citations_numbered_from_1():
    result = engine().retrieve("surdosage metformine", medicament="metformine")
    assert [(c.index, c.rubrique_num, c.page) for c in result.citations] == [(1, "4.9", 9), (2, "4.4", 5)]
    assert result.citations[0].rerank_score == 2.0
    assert result.latencies.retrieval_ms == 12.0
    assert result.fused_count == 3


def test_retrieve_passes_filters_to_retriever():
    eng = engine()
    eng.retrieve("q", medicament="metformine", category="rcp")
    assert eng.retriever.calls == [("q", "metformine", "rcp")]


def test_without_reranker_keeps_rrf_order():
    eng = RAGEngine(FakeRetriever(fused()), None, FakeLLM(), final_top_k=2)
    assert [c.rubrique_num for c in eng.retrieve("q").citations] == ["4.4", "4.9"]


async def test_answer_builds_prompt_with_reranked_citations():
    llm = FakeLLM(text=" Hémodialyse [1]. ")
    result = await engine(llm=llm).answer("surdosage ?")
    assert result.answer == "Hémodialyse [1]." and not result.refused
    user = llm.messages[0][1]["content"]
    assert "[1] metformine — RCP (metformine_rcp), rubrique 4.9 Surdosage, page 9" in user
    assert "[2] metformine — RCP (metformine_rcp), rubrique 4.4 Mises en garde, page 5" in user
    assert "[3]" not in user
    assert result.latencies.ttft_ms is None and result.latencies.total_ms >= 0


async def test_answer_refuses_without_context_and_skips_llm():
    llm = FakeLLM()
    result = await engine(candidates=[], llm=llm).answer("q")
    assert result.refused and result.answer == REFUSAL and result.citations == []
    assert llm.messages == []


async def test_answer_refuses_below_rerank_threshold():
    llm = FakeLLM()
    result = await engine(llm=llm, rerank_min_score=5.0).answer("surdosage")
    assert result.refused and llm.messages == []


async def test_answer_marks_llm_refusal():
    result = await engine(llm=FakeLLM(text=REFUSAL)).answer("surdosage")
    assert result.refused


async def test_stream_answer_events_and_latencies():
    events = [e async for e in engine().stream_answer("surdosage")]
    assert [e.type for e in events] == ["citations", "token", "token", "done"]
    assert [c.rubrique_num for c in events[0].data] == ["4.9", "4.4"]
    done = events[-1].data
    assert done.answer == "Réponse [1]."
    assert done.latencies.ttft_ms is not None
    assert done.latencies.ttft_ms <= done.latencies.total_ms


async def test_stream_answer_refusal_without_context():
    llm = FakeLLM()
    events = [e async for e in engine(candidates=[], llm=llm).stream_answer("q")]
    assert [e.type for e in events] == ["citations", "token", "done"]
    assert events[1].data == REFUSAL and events[2].data.refused
    assert llm.messages == []


async def test_answer_without_llm_raises():
    eng = RAGEngine(FakeRetriever(fused()), None, None)
    with pytest.raises(RuntimeError):
        await eng.answer("q")


def test_reranker_only_scores_the_first_rerank_candidates():
    model = KeywordCrossEncoder("surdosage")
    eng = RAGEngine(FakeRetriever(fused()), Reranker(model), FakeLLM(), final_top_k=5, rerank_candidates=2)
    result = eng.retrieve("surdosage")
    assert len(model.pairs) == 2
    assert [c.rubrique_num for c in result.citations] == ["4.9", "4.4"]
