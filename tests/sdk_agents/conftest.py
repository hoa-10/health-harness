import pytest


@pytest.fixture(autouse=True)
def _endpoint_is_up(monkeypatch):
    """Benchmark-loop tests talk to fake SDKs; the model endpoint check would otherwise hit the network.
    Tests about waiting for a lost endpoint patch `_endpoint_up` themselves."""
    from baselines.sdk import run_sdk_agents as runner
    monkeypatch.setattr(runner, "_endpoint_up", lambda base_url, api_key: True)


@pytest.fixture(autouse=True)
def _log_in_tmp(monkeypatch, tmp_path):
    """Progress logs go to the test's temp dir, never into the repo's results/."""
    from baselines.sdk import run_sdk_agents as runner
    monkeypatch.setattr(runner, "LOG_FILE", tmp_path / "sdk_agents.log")
