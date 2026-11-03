import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.end2end.eval_e2e import (
    ablation_config,
    backend_trace,
    format_progress,
    is_provider_exhaustion,
    pending_jobs,
    question_workspace,
    run_with_workers,
    temperature_setting,
    validate_parallelism,
    run_harness,
)
from eval.end2end.run_ablation import controlled_environment


@pytest.mark.parametrize("name,reasoning,verification,repair", [
    ("legacy", False, False, False),
    ("reasoning_only", True, False, False),
    ("verify_only", False, True, False),
    ("verify_repair", False, True, True),
    ("full", True, True, True),
])
def test_ablation_protocols_toggle_only_loop_components(name, reasoning, verification, repair):
    config = ablation_config(name, max_parallel=2)

    assert (config.reasoning_enabled, config.verification_enabled,
            config.semantic_repair_enabled) == (reasoning, verification, repair)
    assert config.max_parallel == 2


def test_backend_trace_records_actual_successful_fallback_model():
    session = SimpleNamespace(events=[
        SimpleNamespace(type="llm/attempt", role="hard", provider="9router", model="remote",
                        outcome="failure", reason="HTTP 429", elapsed_ms=10.0),
        SimpleNamespace(type="llm/attempt", role="hard", provider="local-qwen", model="qwen-9b",
                        outcome="success", reason=None, elapsed_ms=20.0),
    ])

    trace, actual = backend_trace(session)

    assert actual == {"provider": "local-qwen", "model": "qwen-9b"}
    assert trace[0]["reason"] == "HTTP 429"
    assert trace[1]["outcome"] == "success"


@pytest.mark.parametrize("message", [
    'Error: HTTP 503: [cline/model] [402]: insufficient_credits',
    'HTTP 503: [github/model] [429]: exceeded your quota',
    'HTTP 503: [antigravity/model] Unavailable (reset after 163h)',
])
def test_provider_exhaustion_is_not_scored_as_a_wrong_answer(message):
    assert is_provider_exhaustion(message)


def test_ordinary_agent_failure_is_not_misclassified_as_provider_exhaustion():
    assert not is_provider_exhaustion("no task produced any conclusion or verified evidence")


def test_pending_jobs_skips_saved_question_mode_pairs():
    sample = [{"id": "q1"}, {"id": "q2"}]
    modes = ["harness", "direct"]
    done = {("q1", "harness"): {"choice": "A"}}

    assert [(row["id"], mode) for row, mode in pending_jobs(sample, modes, done)] == [
        ("q1", "direct"), ("q2", "harness"), ("q2", "direct"),
    ]


def test_lead_resume_does_not_reuse_legacy_jev_answers():
    sample = [{"id": "q1"}]
    done = {("q1", "harness"): {"choice": "A", "routing": "jev"}}
    assert pending_jobs(sample, ["harness"], done, routing="lead") == [(sample[0], "harness")]


@pytest.mark.asyncio
async def test_eval_lead_does_not_pass_saved_tier(monkeypatch, tmp_path):
    seen = {}

    async def fake_task(question, **kwargs):
        seen.update(kwargs)
        state = SimpleNamespace(
            input=SimpleNamespace(decision={"tier": "lead"}), mode="SELF", mode_reason="focused",
            assumptions="none", choice=None, answer="Answer: A", withheld="", warnings=[],
            budget=SimpleNamespace(llm_calls=1, usage={"total_tokens": 12}, cost=0),
            plan=SimpleNamespace(nodes=[]), nodes={}, failure=None, verifications=[],
        )
        return SimpleNamespace(state=state, session=SimpleNamespace(events=[]))

    monkeypatch.setattr("eval.end2end.eval_e2e.run_task", fake_task)
    record = await run_harness({"id": "q1", "question": "Q", "answer": "A", "tier": "hard"},
                               SimpleNamespace(name="test"), True, workspace=tmp_path, routing="lead")
    assert "tier" not in seen and "routing" not in seen
    assert record["mode"] == "SELF" and record["assumptions"] == "none"


def test_pending_jobs_can_rerun_only_saved_failures():
    sample = [{"id": "q1"}]
    modes = ["harness", "direct"]
    done = {
        ("q1", "harness"): {"choice": None},
        ("q1", "direct"): {"choice": "B"},
    }

    assert [(row["id"], mode) for row, mode in pending_jobs(sample, modes, done, True)] == [
        ("q1", "harness"),
    ]


def test_pending_jobs_reruns_a_result_from_the_wrong_model():
    sample = [{"id": "q1"}]
    done = {("q1", "harness"): {"choice": "A", "actual_provider": "9router",
                                  "actual_model": "fallback-model"}}

    assert pending_jobs(sample, ["harness"], done, provider="9router", model="fixed-model") == [
        (sample[0], "harness"),
    ]


def test_ablation_environment_pins_provider_temperature_and_model():
    env = controlled_environment({}, provider="local", temperature="0.6", model="qwen-27b")

    assert env["E2E_PROVIDER"] == "local" and env["E2E_TEMPERATURE"] == "0.6"
    assert env["E2E_REQUIRE_MODEL"] == "qwen-27b"


def test_temperature_setting_can_omit_unsupported_parameter():
    assert temperature_setting("default") is None
    assert temperature_setting("none") is None
    assert temperature_setting("0") == 0.0


def test_pending_jobs_reruns_answers_from_another_backend_or_a_dropped_connection():
    sample = [{"id": "q1"}, {"id": "q2"}, {"id": "q3"}]
    done = {
        ("q1", "harness"): {"choice": "A", "actual_provider": "local-qwen"},
        ("q2", "harness"): {"choice": None, "failure": "crash: RuntimeError: routing failed: ConnectError: x"},
        ("q3", "harness"): {"choice": "B", "actual_provider": "9router"},
    }

    assert [row["id"] for row, _ in pending_jobs(sample, ["harness"], done, provider="9router")] == ["q1", "q2"]
    dropped = {("q1", "harness"): {"choice": None, "failure": "ReadError: "},
               ("q2", "harness"): {"choice": None, "failure": "RuntimeError: provider error: stream ended before completion"},
               ("q3", "harness"): {"choice": None, "failure": "planner stopped: max-tokens"},
               ("q4", "harness"): {"choice": None, "failure": 'direct agent stopped: error: Error: HTTP 504: {"error"'}}
    assert [row["id"] for row, _ in pending_jobs(sample + [{"id": "q4"}], ["harness"], dropped)] == [
        "q1", "q2", "q4"]


def test_progress_line_has_run_name_item_total_and_eta():
    line = format_progress("health-auto", 2, 4, 12.3, 30.0)

    assert "[health-auto]" in line and "[2/4]" in line
    assert "item=12.3s" in line and "total=30.0s" in line and "ETA=30.0s" in line


def test_parallelism_is_bounded_for_normal_machine():
    assert validate_parallelism(4, 1) == (4, 1)
    with pytest.raises(ValueError, match="workers"):
        validate_parallelism(6, 1)
    with pytest.raises(ValueError, match="inner-parallel"):
        validate_parallelism(4, 0)


def test_each_question_gets_an_isolated_workspace(tmp_path):
    a = question_workspace(tmp_path, "Lit/user:1", "harness")
    b = question_workspace(tmp_path, "Lit/user:2", "harness")

    assert a != b
    assert a.parent == b.parent == tmp_path
    assert all(c not in a.name for c in "/:")


@pytest.mark.asyncio
async def test_worker_pool_never_exceeds_requested_concurrency():
    active = 0
    peak = 0
    completed = []

    async def handler(item):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return item * 2

    async def on_result(worker_id, item, result):
        completed.append((worker_id, item, result))

    await run_with_workers(list(range(12)), 4, handler, on_result)

    assert peak == 4
    assert sorted((item, result) for _, item, result in completed) == [(i, i * 2) for i in range(12)]
    assert {worker_id for worker_id, _, _ in completed} <= {1, 2, 3, 4}


def test_protocol_comparison_pairs_questions_and_reports_noise(tmp_path):
    from eval.end2end import compare_protocols as cp

    def write(name, correct, verifications=None):
        path = tmp_path / name
        path.write_text("\n".join(json.dumps({"id": f"q{i}", "mode": "harness", "correct": c, "choice": "A",
                                              "llm_calls": 4, "tools": ["t"], "usage": {"total_tokens": 100},
                                              "seconds": 2.0, "verifications": verifications})
                                  for i, c in enumerate(correct)), encoding="utf-8")
        return str(path)

    ref = write("legacy.jsonl", [True, False, False, True])
    full = write("full.jsonl", [True, True, True, False],
                 [{"status": "revise"}, {"status": "pass"}])
    again = write("legacy_again.jsonl", [True, False, True, True])
    text = cp.report([ref, full], again)
    assert cp.flips(cp.load(ref), cp.load(full)) == (4, 2, 1)
    assert "flips 1 of 4" in text and "repaired 4 questions" in text
    assert cp.sign_test(2, 1) == 1.0 and cp.sign_test(10, 0) < 0.01



def test_default_temperature_follows_qwen_thinking_mode_guidance():
    import eval.end2end.eval_e2e as e
    assert e.DEFAULT_TEMPERATURE == "0.6"


def test_an_infrastructure_error_skips_the_question_until_keys_run_out_or_errors_keep_coming():
    """A transient outage costs one question (rerun next time), not the whole run; spent keys or a long
    streak of outages stop it."""
    from eval.end2end.eval_e2e import infra_action
    assert infra_action("HTTP 503: upstream unavailable", in_a_row=1) == "skip"
    assert infra_action("iteracompute: all 17 API keys are spent (quota exhausted)", in_a_row=1) == "stop"
    assert infra_action("HTTP 502: bad gateway", in_a_row=10) == "stop"


async def test_server_check_uses_a_key_that_is_not_spent(monkeypatch):
    import dsh_py.llm.providers as providers
    from eval.end2end import eval_e2e
    from dsh_py.llm.providers import LlmProvider, ROLES
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k1", models=dict.fromkeys(ROLES, "m"),
                           extra_api_keys=("k2",))
    providers._SPENT_KEYS.add("k1")
    seen = []

    class Client:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url, headers):
            seen.append(headers["Authorization"])
            return type("R", (), {"status_code": 200})()

    monkeypatch.setattr(eval_e2e.httpx, "AsyncClient", Client)
    assert await eval_e2e.server_up(provider) and seen == ["Bearer k2"]


def test_each_question_trace_is_written_next_to_the_results(tmp_path):
    from types import SimpleNamespace
    from eval.end2end.eval_e2e import write_trace
    node = SimpleNamespace(id="direct", agent="general_agent", question="q", conclusion="Answer: A",
                           trace=[{"call": "summarize", "args": "{}"}])
    state = SimpleNamespace(nodes={"direct": node}, choice="A")
    path = write_trace(tmp_path / "run_traces", {"id": "q1", "answer": "B"}, state, [{"stage": "direct/started"}])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "q1.json" and data["choice"] == "A" and data["truth"] == "B"
    assert data["nodes"][0]["trace"][0]["call"] == "summarize" and data["pipeline"][0]["stage"] == "direct/started"


def test_server_errors_are_rerun_not_scored():
    sample = [{"id": "q1"}, {"id": "q2"}]
    done = {("q1", "harness"): {"choice": None, "failure": "lead stopped: HTTP 500: internal error"},
            ("q2", "harness"): {"choice": None, "failure": "worker stopped: stream reached its idle timeout"}}
    assert [row["id"] for row, _ in pending_jobs(sample, ["harness"], done)] == ["q1", "q2"]


async def test_direct_prompt_is_cut_to_the_providers_own_window(monkeypatch):
    from types import SimpleNamespace
    from eval.end2end import eval_e2e as e
    days = "\n".join(f"  2025-01-{d:02d}: Steps={1000 + d}" for d in range(1, 29))
    text = f"=== SENSOR DATA (row) ===\n{days}\n=== QUESTION ===\nq"
    provider = SimpleNamespace(base_url="http://nowhere.invalid/v1", api_key="k", context_window=e.OUTPUT_TOKENS + 400)
    prompt, kept, total = await e.fit_prompt(text, provider)
    assert total == 28 and kept < 28 and int(len(prompt) / 1.3) <= 100
