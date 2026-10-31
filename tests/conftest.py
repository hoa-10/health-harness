import pytest


@pytest.fixture(autouse=True)
def _fresh_spent_keys(monkeypatch):
    """Spent API keys are remembered process-wide; every test starts with none."""
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "_SPENT_KEYS", set())


@pytest.fixture(autouse=True)
def _no_resting_keys(monkeypatch):
    """Rate-limited keys rest process-wide; every test starts with none resting."""
    import dsh_py.llm.providers as providers
    if hasattr(providers, "_KEY_REST_UNTIL"):
        monkeypatch.setattr(providers, "_KEY_REST_UNTIL", {})
