"""Fixture commune à tests/ et backend/tests/ : les tests ne dépendent pas du .env local.

scripts/config.py appelle load_dotenv() à l'import : les variables du .env du poste (LLM_PROVIDER,
GROQ_API_KEY, RERANK_ENABLED…) arrivent dans os.environ et seraient lues par Settings, même avec
_env_file=None. En CI il n'y a pas de .env : on retire ces variables pour avoir le même comportement
partout (et ne jamais exposer une vraie clé à un test).
"""

import pytest

from app.core.config import Settings


@pytest.fixture(autouse=True)
def isolated_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
