import pytest


@pytest.fixture(autouse=True)
def _fresh_spent_keys(monkeypatch):
    """Spent API keys are remembered process-wide; every test starts with none."""
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "_SPENT_KEYS", set())
