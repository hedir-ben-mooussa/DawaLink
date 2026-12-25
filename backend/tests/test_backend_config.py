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


def test_async_database_url_keeps_other_drivers():
    from app.core.config import Settings

    assert (
        Settings(_env_file=None, database_url="postgres://u@h/db").async_database_url
        == "postgresql+asyncpg://u@h/db"
    )
    assert (
        Settings(_env_file=None, database_url="sqlite+aiosqlite:///x.db").async_database_url
        == "sqlite+aiosqlite:///x.db"
    )


def test_backend_package_adds_its_folder_to_sys_path(monkeypatch):
    """« uvicorn backend.app.main:app » depuis la racine : backend/ est ajouté au chemin d'import."""
    import runpy
    import sys

    import app

    backend_dir = app._BACKEND_DIR
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != backend_dir])
    runpy.run_path(app.__file__)
    assert sys.path[0] == backend_dir


def test_latencies_to_dict_and_label_normalization():
    from app.models import Latencies
    from app.schemas import normalize_label

    assert Latencies(1.0, 2.0, None, 3.0).to_dict() == {
        "retrieval_ms": 1.0, "rerank_ms": 2.0, "ttft_ms": None, "total_ms": 3.0
    }  # fmt: skip
    assert normalize_label(" Oméprazole ") == "omeprazole"
    assert normalize_label("   ") is None
    assert normalize_label(42) == 42
