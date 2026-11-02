import pytest


@pytest.fixture(autouse=True)
def _endpoint_is_up(monkeypatch):
    """Benchmark-loop tests talk to fake SDKs; the model endpoint check would otherwise hit the network.
    Tests about waiting for a lost endpoint patch `_endpoint_up` themselves."""
    from scripts import run_sdk_agents as runner
    monkeypatch.setattr(runner, "_endpoint_up", lambda base_url, api_key: True)
