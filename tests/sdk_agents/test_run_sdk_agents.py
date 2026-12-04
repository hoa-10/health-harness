from __future__ import annotations

import asyncio
import json
import re

import pytest

from baselines.sdk import run_sdk_agents as runner


def test_progress_log_appears_in_terminal_and_append_only_file(monkeypatch, tmp_path, capsys):
    log_file = tmp_path / "sdk_agents.log"
    monkeypatch.setattr(runner, "LOG_FILE", log_file)
    runner.log_progress("first item: correct")
    runner.log_progress("second item: wrong")
    terminal = capsys.readouterr().out
    saved = log_file.read_text(encoding="utf-8")
    assert "first item: correct" in terminal
    assert "second item: wrong" in terminal
    assert saved.count("first item: correct") == 1
    assert saved.count("second item: wrong") == 1
    assert all(re.match(r"^\[\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", line)
               for line in saved.splitlines())


SAMPLE = """=== USER PROFILE ===
age: 45, sex: F
=== SENSOR DATA ===
2025-01-01: Steps=1000, RHR=70
2025-01-02: Steps=2000, RHR=65
2025-01-03: Steps=3000, RHR=60
=== QUESTION ===
Which statement is best supported?
=== OPTIONS ===
A. Steps rose.
B. Steps fell.
"""


def test_public_item_never_contains_gold_answer():
    row = {"id": "q1", "question": SAMPLE, "answer": "A", "category": "trend_shape"}
    public = runner.public_item(row)
    assert "answer" not in public
    assert "A. Steps rose." in runner.build_prompt(public, runner.compact_question(SAMPLE))
    assert "gold" not in runner.build_prompt(public, runner.compact_question(SAMPLE)).lower()


def test_toolbox_wraps_existing_deterministic_wearable_analysis():
    tools = runner.WearableToolbox.from_question(SAMPLE)
    inspected = tools.inspect_data()
    stats = tools.analyze_metric("steps", "summary")
    trend = tools.analyze_metric("steps", "trend")
    assert inspected["status"] == "success"
    assert inspected["data"]["metrics"]["steps"]["records"] == 3
    assert stats["data"]["result"]["n"] == 3
    assert trend["status"] == "success"


def _nested_keys(value):
    if isinstance(value, dict):
        return set(value) | {key for child in value.values() for key in _nested_keys(child)}
    if isinstance(value, list):
        return {key for child in value for key in _nested_keys(child)}
    return set()


def test_toolbox_exposes_only_neutral_calculation_tools():
    toolbox = runner.WearableToolbox.from_question(SAMPLE)
    assert [tool.__name__ for tool in toolbox.callables()] == [
        "inspect_data",
        "analyze_metric",
        "analyze_relationship",
    ]
    assert not hasattr(toolbox, "assess_health")
    assert not hasattr(toolbox, "match_option")


def test_analysis_tools_remove_preinterpreted_labels_and_descriptions():
    metric_result = runner.WearableToolbox.from_question(SAMPLE).analyze_metric("steps", "trend")
    relationship_result = runner.WearableToolbox.from_question(SAMPLE).analyze_relationship(
        "correlation", "steps", "rhr"
    )
    forbidden = {"label", "description", "expected_pattern_from_blood", "recommended_option"}
    assert not (_nested_keys(metric_result) & forbidden)
    assert not (_nested_keys(relationship_result) & forbidden)


def test_parse_answer_accepts_concise_output_and_rejects_ambiguity():
    ten_options = dict.fromkeys("ABCDEFGHIJ", "choice")
    assert runner.parse_answer("ANSWER: B", {"A": "x", "B": "y"}) == "B"
    assert runner.parse_answer("B", {"A": "x", "B": "y"}) == "B"
    assert runner.parse_answer("Reasoning mentioned J.\nAnswer: **B**", ten_options) == "B"
    with pytest.raises(ValueError, match="exactly one"):
        runner.parse_answer("A or B", {"A": "x", "B": "y"})
    with pytest.raises(ValueError, match="exactly one"):
        runner.parse_answer("Reasoning mentioned B and J but omitted the final line.", ten_options)


@pytest.mark.asyncio
async def test_codex_turn_is_explicitly_interrupted_on_timeout():
    class SlowHandle:
        interrupted = False

        async def run(self):
            await asyncio.sleep(10)

        async def interrupt(self):
            self.interrupted = True

    class Thread:
        def __init__(self):
            self.handle = SlowHandle()

        async def turn(self, prompt, **kwargs):
            assert prompt == "question"
            assert kwargs["sandbox"] == "read-only"
            return self.handle

    thread = Thread()
    with pytest.raises(TimeoutError):
        await runner._run_codex_turn(thread, "question", "read-only", timeout_seconds=0.01)
    assert thread.handle.interrupted is True


def test_result_record_scores_without_putting_answer_in_model_input():
    row = {"id": "q1", "question": SAMPLE, "answer": "A", "category": "trend_shape"}
    record = runner.make_result(row, "codex_sdk", "ANSWER: A", 1.5, usage={"input_tokens": 10})
    assert record["predicted_answer"] == "A"
    assert record["gold_answer"] == "A"
    assert record["correct"] is True


def test_resume_keys_only_skip_successful_rows(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(
        json.dumps({
            "question_id": "q1",
            "sdk": "codex_sdk",
            "status": "success",
            "protocol": runner.BENCHMARK_PROTOCOL,
        }) + "\n"
        + json.dumps({"question_id": "q2", "sdk": "codex_sdk", "status": "success"}) + "\n"
        + json.dumps({
            "question_id": "q1",
            "sdk": "antigravity_sdk",
            "status": "error",
            "protocol": runner.BENCHMARK_PROTOCOL,
        }) + "\n",
        encoding="utf-8",
    )
    assert runner.completed_keys(path) == {("q1", "codex_sdk")}


def test_default_configuration_targets_full_wearableqa_benchmark():
    assert runner.QUESTIONS_FILE.name == "wearableqa_test.parquet"
    assert runner.SDKS == ("codex_sdk", "antigravity_sdk")
    assert runner.LIMIT is None
    assert runner.ITEM_TIMEOUT_SECONDS == 180
    assert runner.MCP_TOOL_TIMEOUT_SECONDS == 30
    assert runner.MAX_TOOL_CALLS == 2
    assert runner.MAX_ITEM_ATTEMPTS == 3
    assert runner.BENCHMARK_PROTOCOL == "neutral_tools_v2"
    assert runner.RUNNER_VERSION == "sdk-key-failover-v4"
    assert runner.OUTPUT_FILE.name == "sdk_agents_neutral_comparison.jsonl"


def test_prompt_contains_fixed_loop_limits():
    prompt = runner.build_prompt({"id": "q1", "question": SAMPLE}, runner.compact_question(SAMPLE))
    assert "at most 2 tool calls" in prompt
    assert "Never repeat" in prompt


def test_toolbox_hard_limits_calls_and_repeated_arguments():
    toolbox = runner.WearableToolbox.from_question(SAMPLE)
    inspect_data, analyze_metric, analyze_relationship = toolbox.callables()
    assert inspect_data()["status"] == "success"
    assert analyze_metric("steps", "summary")["status"] == "success"
    blocked = analyze_relationship("correlation", "steps", "rhr")
    assert blocked["status"] == "error"
    assert "tool-call limit" in blocked["summary"]

    duplicate_box = runner.WearableToolbox.from_question(SAMPLE)
    inspect_again = duplicate_box.callables()[0]
    assert inspect_again()["status"] == "success"
    duplicate = inspect_again()
    assert duplicate["status"] == "error"
    assert "repeated tool call" in duplicate["summary"]


def test_settings_accept_qwen_loopback_on_same_hpc_node(monkeypatch):
    monkeypatch.setenv("QWEN_BASE_URL", "https://qwen.example.edu/v1")
    monkeypatch.setenv("QWEN_MODEL", "Qwen3.8-27B-UD-Q4_K_XL")
    assert runner.settings()[0] == "https://qwen.example.edu/v1"
    assert runner.settings()[2] == "Qwen3.8-27B-UD-Q4_K_XL"

    monkeypatch.setenv("QWEN_BASE_URL", "http://127.0.0.1:18080/v1")
    assert runner.settings()[0] == "http://127.0.0.1:18080/v1"


def test_settings_falls_back_to_existing_local_llm_variables(monkeypatch):
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "/models/Qwen3.8-27B-UD-Q4_K_XL.gguf")
    base_url, _, model = runner.settings()
    assert base_url == "http://127.0.0.1:8080/v1"
    assert model.endswith("Qwen3.8-27B-UD-Q4_K_XL.gguf")


def test_no_proxy_is_configured_for_llama_host(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "internal.example")
    monkeypatch.delenv("no_proxy", raising=False)
    runner.configure_no_proxy("http://127.0.0.1:8080/v1")
    assert "127.0.0.1" in runner.os.environ["NO_PROXY"]
    assert runner.os.environ["NO_PROXY"] == runner.os.environ["no_proxy"]


def test_server_busy_reads_both_llama_cpp_slot_formats(monkeypatch):
    import io
    import json as _json

    def opener_for(payload):
        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class Opener:
            def open(self, request, timeout):
                return Resp(_json.dumps(payload).encode())
        return lambda *a: Opener()

    for payload, busy in (([{"is_processing": True}], True), ([{"is_processing": False}], False),
                          ([{"state": 1}], True), ([{"state": 0}], False), ({"error": "disabled"}, None)):
        monkeypatch.setattr(runner.urllib.request, "build_opener", opener_for(payload))
        assert runner._server_busy("http://127.0.0.1:8080/v1", "k") is busy


async def test_wait_until_idle_waits_out_an_abandoned_request(monkeypatch):
    states = iter([True, True, False])
    monkeypatch.setattr(runner, "_server_busy", lambda *a: next(states))
    real_sleep = runner.asyncio.sleep
    monkeypatch.setattr(runner.asyncio, "sleep", lambda s: real_sleep(0))
    await runner.wait_until_idle("http://127.0.0.1:8080/v1", "k", limit=60)
    assert next(states, "drained") == "drained"


async def test_timeouts_are_skipped_without_stopping_the_run(monkeypatch, tmp_path):
    """Each item times out; the run must go through all of them instead of stopping after 3."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [{"id": f"q{i}", "question": SAMPLE, "answer": "A", "category": "c", "reasoning_group": "g"}
            for i in range(5)]
    data = tmp_path / "q.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data)
    monkeypatch.setattr(runner, "QUESTIONS_FILE", data)
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(runner, "OUTPUT_FILE", tmp_path / "out.jsonl")
    monkeypatch.setattr(runner, "SUMMARY_FILE", tmp_path / "summary.json")
    monkeypatch.setattr(runner, "CONTEXT_FILE", tmp_path / "ctx.json")
    monkeypatch.setattr(runner, "load_env", lambda: None)
    monkeypatch.setattr(runner, "endpoint_preflight", lambda *a: "qwen3.8-27b")
    monkeypatch.setattr(runner, "sdk_preflight", lambda sdks: None)
    monkeypatch.setattr(runner, "_server_busy", lambda *a: False)
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0)
    monkeypatch.setattr(runner, "SDKS", runner.SDKS)   # benchmark() rebinds these globals; restore after
    monkeypatch.setattr(runner, "LIMIT", runner.LIMIT)
    monkeypatch.setenv("BENCHMARK_SDKS", "codex_sdk")

    calls = 0

    async def slow(prompt, timeout=None):
        nonlocal calls
        calls += 1
        raise TimeoutError("Codex turn exceeded 600s and was interrupted")

    monkeypatch.setattr(runner, "run_codex", slow)
    await runner.benchmark()
    records = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 5 and all(record["status"] == "error" for record in records)
    assert calls == 5
    assert all(record["attempts"] == 1 and record["retryable"] is True for record in records)


def test_wrapped_sdk_timeout_is_classified_as_retryable():
    class InternalRpcError(RuntimeError):
        pass

    assert runner.is_retryable_error(
        InternalRpcError("JSON-RPC -32603: upstream request timed out after 180 seconds")
    )
    assert runner.is_retryable_error(RuntimeError("connection reset by peer"))
    assert runner.is_retryable_error(RuntimeError(
        '{"error":{"type":"exceed_context_size_error",'
        '"message":"request (32815 tokens) exceeds the available context size (32768 tokens)"}}'
    ))
    assert not runner.is_retryable_error(ValueError("expected exactly one answer, got B and J"))


def test_codex_config_uses_real_llama_context_and_compacts_before_the_limit():
    config = runner.build_codex_config("http://127.0.0.1:8080/v1")
    assert config["model_context_window"] == 32768
    assert config["model_auto_compact_token_limit"] <= 20000
    assert config["model_auto_compact_token_limit"] < config["model_context_window"]
    assert config["model_providers"]["local_qwen_benchmark"]["base_url"].endswith("/v1")


def test_iteracompute_settings_and_key_pool(monkeypatch):
    monkeypatch.setenv("SDK_AGENT_BACKEND", "iteracompute")
    monkeypatch.setenv("SDK_AGENT_API_KEYS", "first-key, second-key, first-key")
    assert runner.settings() == (
        "https://api.iteracompute.com/v1", "first-key", "qwen/qwen3.8-27b"
    )
    pool = runner.ApiKeyPool.from_environment()
    assert pool.current() == (0, "first-key")
    assert pool.advance_exhausted() == (1, "second-key")
    assert pool.advance_exhausted() is None


def test_quota_classification_does_not_rotate_for_temporary_rate_limit():
    assert runner.is_key_exhausted(RuntimeError("monthly token quota exhausted"))
    assert not runner.is_key_exhausted(RuntimeError("429 rate limit; retry after 60 seconds"))
    assert runner.is_temporary_rate_limit(RuntimeError("429 rate limit; retry after 60 seconds"))


def test_error_message_redacts_all_configured_keys():
    message = runner.safe_error(RuntimeError("Authorization: Bearer first-key; then second-key"),
                                ["first-key", "second-key"])
    assert "first-key" not in message and "second-key" not in message
    assert message.count("[REDACTED]") == 2


def test_remote_backend_supports_both_sdk_protocols(monkeypatch):
    monkeypatch.setenv("SDK_AGENT_BACKEND", "iteracompute")
    runner.validate_backend_sdks(("codex_sdk",))
    runner.validate_backend_sdks(("antigravity_sdk",))
    config = runner.build_codex_config("http://127.0.0.1:12345/v1")
    assert config["model_context_window"] == 131072
    assert config["model_reasoning_effort"] == "none"


def test_authenticated_relay_supplies_key_and_rotates_on_invalid_key(monkeypatch):
    import io
    import urllib.request
    import urllib.error

    seen = []

    class FakeResponse(io.BytesIO):
        status = 200
        headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def upstream(request, timeout):
        key = request.headers["Authorization"]
        seen.append(key)
        assert json.loads(request.data)["reasoning_effort"] == "none"
        if key == "Bearer first-key":
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {},
                                         io.BytesIO(b'{"error":{"code":"invalid_api_key"}}'))
        return FakeResponse(b'{"ok":true}')

    monkeypatch.setattr(runner.urllib.request, "urlopen", upstream)
    pool = runner.ApiKeyPool(["first-key", "second-key"])
    with runner.AuthenticatedRelay("https://api.example.test/v1", pool) as relay:
        request = urllib.request.Request(relay.base_url + "/chat/completions", data=b"{}",
                                         headers={"Content-Type": "application/json"})
        # Use an opener so this local request bypasses the patched upstream function.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request) as response:
            assert json.load(response) == {"ok": True}
    assert seen == ["Bearer first-key", "Bearer second-key"]
    assert pool.current()[0] == 1


async def test_transient_failure_retries_same_question_then_records_success(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = tmp_path / "q.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"id": "q1", "question": SAMPLE, "answer": "A", "category": "c", "reasoning_group": "g"}
    ]), data)
    monkeypatch.setattr(runner, "QUESTIONS_FILE", data)
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(runner, "OUTPUT_FILE", tmp_path / "out.jsonl")
    monkeypatch.setattr(runner, "SUMMARY_FILE", tmp_path / "summary.json")
    monkeypatch.setattr(runner, "CONTEXT_FILE", tmp_path / "ctx.json")
    monkeypatch.setattr(runner, "load_env", lambda: None)
    monkeypatch.setattr(runner, "endpoint_preflight", lambda *a: "qwen3.8-27b")
    monkeypatch.setattr(runner, "sdk_preflight", lambda sdks: None)
    monkeypatch.setattr(runner, "_server_busy", lambda *a: False)
    monkeypatch.setattr(runner, "RETRY_BACKOFF_SECONDS", 0)
    monkeypatch.setattr(runner, "SDKS", runner.SDKS)
    monkeypatch.setattr(runner, "LIMIT", runner.LIMIT)
    monkeypatch.setenv("BENCHMARK_SDKS", "codex_sdk")
    calls = 0

    async def flaky(prompt, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("InternalRpcError: connection reset")
        return "ANSWER: A", {"total_tokens": 12}

    monkeypatch.setattr(runner, "run_codex", flaky)
    await runner.benchmark()

    records = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert calls == 2
    assert len(records) == 1
    assert records[0]["status"] == "success" and records[0]["attempts"] == 2


async def test_nonretryable_item_errors_never_stop_remaining_questions(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [{"id": f"q{i}", "question": SAMPLE, "answer": "A", "category": "c", "reasoning_group": "g"}
            for i in range(5)]
    data = tmp_path / "q.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data)
    monkeypatch.setattr(runner, "QUESTIONS_FILE", data)
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(runner, "OUTPUT_FILE", tmp_path / "out.jsonl")
    monkeypatch.setattr(runner, "SUMMARY_FILE", tmp_path / "summary.json")
    monkeypatch.setattr(runner, "CONTEXT_FILE", tmp_path / "ctx.json")
    monkeypatch.setattr(runner, "load_env", lambda: None)
    monkeypatch.setattr(runner, "endpoint_preflight", lambda *a: "qwen3.8-27b")
    monkeypatch.setattr(runner, "sdk_preflight", lambda sdks: None)
    monkeypatch.setattr(runner, "_server_busy", lambda *a: False)
    monkeypatch.setattr(runner, "SDKS", runner.SDKS)
    monkeypatch.setattr(runner, "LIMIT", runner.LIMIT)
    monkeypatch.setenv("BENCHMARK_SDKS", "codex_sdk")
    calls = 0

    async def invalid_answer(prompt, timeout=None):
        nonlocal calls
        calls += 1
        return "B or J", None

    monkeypatch.setattr(runner, "run_codex", invalid_answer)
    await runner.benchmark()

    records = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert calls == 5
    assert len(records) == 5
    assert all(record["status"] == "error" and record["attempts"] == 1 for record in records)


def test_codex_approves_the_read_only_wearable_tools_without_asking():
    """Codex runs with approvals denied (no human); MCP tools need approval by default, so without an explicit
    'approve' every wearable tool call was rejected and the model answered blind."""
    config = runner.build_codex_config("http://127.0.0.1:8080/v1")
    assert config["mcp_servers"]["wearable"]["default_tools_approval_mode"] == "approve"


def test_each_item_gets_its_own_context_file_for_the_mcp_server(tmp_path, monkeypatch):
    """On Windows a context file still open by the previous item's MCP server cannot be replaced (WinError 32)."""
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(runner, "CONTEXT_FILE", tmp_path / "ctx.json")
    first = runner._write_context({"id": "q1", "question": "one"})
    first_handle = open(first, encoding="utf-8")       # still read by the previous item's server
    try:
        second = runner._write_context({"id": "q2", "question": "two"})
    finally:
        first_handle.close()
    assert first != second and json.loads(second.read_text(encoding="utf-8"))["id"] == "q2"
    env = runner.build_codex_config("http://127.0.0.1:8080/v1")["mcp_servers"]["wearable"]["env"]
    assert env["WEARABLE_CONTEXT_FILE"] == str(second)


@pytest.mark.parametrize("message", [
    "RuntimeError: unexpected status 502 Bad Gateway: <!DOCTYPE HTML>",
    "unexpected status 503 Service Unavailable",
    "unexpected status 504 Gateway Timeout",
])
def test_gateway_errors_are_retried(message):
    assert runner.is_retryable_error(RuntimeError(message))


def test_items_get_more_than_one_retry_for_transient_errors():
    assert runner.MAX_ITEM_ATTEMPTS >= 3


def test_any_monthly_limit_rotates_the_sdk_key_but_a_per_minute_limit_does_not():
    assert runner.is_key_exhausted(RuntimeError("Your free model account monthly token limit is exceeded"))
    assert not runner.is_key_exhausted(RuntimeError("Your free model account token rate limit is exceeded; retry shortly"))


def test_local_context_window_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("SDK_AGENT_BACKEND", raising=False)
    monkeypatch.setenv("SDK_CONTEXT_WINDOW", "20480")
    config = runner.build_codex_config("http://127.0.0.1:8080/v1")
    assert config["model_context_window"] == 20480
    assert config["model_auto_compact_token_limit"] < 20480 * 0.7


@pytest.mark.asyncio
async def test_an_unreachable_server_is_waited_for_instead_of_failing_items(monkeypatch):
    states = iter([False, False, True])
    monkeypatch.setattr(runner, "_endpoint_up", lambda base_url, api_key: next(states))
    monkeypatch.setattr(runner, "ENDPOINT_POLL_SECONDS", 0)
    assert await runner.wait_for_endpoint("http://x/v1", "k", limit=5) is True


@pytest.mark.asyncio
async def test_waiting_for_the_server_gives_up_after_the_limit(monkeypatch):
    monkeypatch.setattr(runner, "_endpoint_up", lambda base_url, api_key: False)
    monkeypatch.setattr(runner, "ENDPOINT_POLL_SECONDS", 0)
    assert await runner.wait_for_endpoint("http://x/v1", "k", limit=0) is False


def test_a_locked_file_write_is_retried(tmp_path, monkeypatch):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("[WinError 32] The process cannot access the file")

    monkeypatch.setattr(runner, "WRITE_RETRY_SECONDS", 0)
    runner._retry_write(flaky)
    assert len(calls) == 3


def test_preparing_each_item_is_guarded():
    import inspect
    source = inspect.getsource(runner.benchmark)
    assert "could not prepare the item, skipped" in source
