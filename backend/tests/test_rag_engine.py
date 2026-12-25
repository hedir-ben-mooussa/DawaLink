import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import qdrant_client
from fakes import FakeLLM, FakeRetriever, KeywordCrossEncoder, payload

import app.services.llm as llm_module
from app.core.config import Settings
from app.services.embeddings import SentenceTransformerEmbedder
from app.services.llm import REFUSAL, GroqLLM, MistralLLM
from app.services.rag_engine import RAGEngine
from app.services.reranker import Reranker, load_cross_encoder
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


# --------------------------------------------------------------------------- from_settings (faux modèles)


class FakeSentenceTransformer:
    def __init__(self, name, dimension=3):
        self.name, self._dimension = name, dimension

    def get_embedding_dimension(self):
        return self._dimension

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        return SimpleNamespace(tolist=lambda: [[0.0, 0.0, 1.0] for _ in texts])


class FakeCrossEncoder:
    def __init__(self, name, max_length):
        self.name, self.max_length = name, max_length

    def predict(self, pairs, **kwargs):
        return [0.5 for _ in pairs]


@pytest.fixture
def fake_models(monkeypatch):
    """sentence_transformers, QdrantClient et le client Mistral remplacés : ni torch, ni réseau."""
    module = SimpleNamespace(SentenceTransformer=FakeSentenceTransformer, CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    qdrant = MagicMock(name="QdrantClient")
    qdrant.scroll.return_value = (
        [SimpleNamespace(id=1, payload=payload("metformine_rcp", "4.9 Surdosage", "x"))],
        None,
    )
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda host, port: qdrant)
    monkeypatch.setattr(llm_module, "create_mistral_client", lambda key, timeout: ("mistral", key, timeout))
    monkeypatch.setattr(
        llm_module, "create_openai_client", lambda key, url, timeout: ("groq", key, url, timeout)
    )
    return qdrant


def test_from_settings_builds_retriever_reranker_and_groq_llm(fake_models):
    settings = Settings(
        _env_file=None, groq_api_key="clé", rerank_enabled=True, final_top_k=3, rerank_min_score=0.2
    )
    eng = RAGEngine.from_settings(settings)
    assert eng.retriever.client is fake_models and len(eng.retriever.bm25) == 1
    assert eng.retriever.embedder.dimension == 3
    assert eng.reranker.model.max_length == 512
    assert isinstance(eng.llm, GroqLLM) and eng.llm.model == "openai/gpt-oss-120b"
    assert eng.llm.client == ("groq", "clé", "https://api.groq.com/openai/v1", 60.0)
    assert eng.llm.reasoning_effort == "low"
    assert (eng.final_top_k, eng.rerank_min_score, eng.rerank_candidates) == (3, 0.2, 20)


def test_from_settings_without_reranker_by_default_and_with_mistral(fake_models):
    settings = Settings(_env_file=None, llm_provider="mistral", mistral_api_key="clé")
    eng = RAGEngine.from_settings(settings)
    assert eng.reranker is None
    assert isinstance(eng.llm, MistralLLM) and eng.llm.client == ("mistral", "clé", 60.0)
    assert eng.llm.model == "mistral-small-latest"


def test_from_settings_without_llm_or_without_key(fake_models):
    assert RAGEngine.from_settings(Settings(_env_file=None), with_llm=False).llm is None
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        RAGEngine.from_settings(Settings(_env_file=None, groq_api_key=""))
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        RAGEngine.from_settings(Settings(_env_file=None, llm_provider="mistral", mistral_api_key=""))


def test_embedder_and_cross_encoder_loaders(fake_models):
    embedder = SentenceTransformerEmbedder("BAAI/bge-m3")
    assert embedder.embed(["a", "b"]) == [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert load_cross_encoder("BAAI/bge-reranker-base").max_length == 512


def test_embedder_without_dimension_is_rejected(monkeypatch):
    module = SimpleNamespace(SentenceTransformer=lambda name: FakeSentenceTransformer(name, dimension=None))
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    with pytest.raises(ValueError, match="dimension"):
        SentenceTransformerEmbedder("x")
