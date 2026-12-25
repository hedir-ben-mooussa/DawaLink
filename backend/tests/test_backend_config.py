from app.core.config import Settings


def test_defaults_without_env_file(monkeypatch):
    for name in ("QDRANT_COLLECTION_NAME", "RERANKER_MODEL_NAME", "LLM_MODEL", "MISTRAL_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.qdrant_collection_name == "dawalink_notices_1024"
    assert s.reranker_model_name == "BAAI/bge-reranker-base"
    assert s.llm_model == "mistral-small-latest"
    assert (s.dense_top_k, s.sparse_top_k, s.rrf_k, s.rerank_candidates, s.final_top_k) == (20, 20, 60, 20, 5)
    assert s.mistral_api_key is None


def test_reads_environment_and_hides_secret(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", "autre")
    monkeypatch.setenv("MISTRAL_API_KEY", "secret-de-test")
    s = Settings(_env_file=None)
    assert s.qdrant_collection_name == "autre"
    assert s.mistral_api_key.get_secret_value() == "secret-de-test"
    assert "secret-de-test" not in repr(s)
