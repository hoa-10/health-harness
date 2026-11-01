"""Jev routing, provider behavior, and tier-specific execution policies."""

from __future__ import annotations
import json

import httpx
import pytest

import dsh_py.runner as runner
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.llm import DeepSeekAdapter, LlmRequest, local_qwen
from tests.fixtures import TEST_MODELS, fake_provider
from dsh_py.llm.providers import (
    LlmProvider,
    ROLES,
    ResilientLlmClient,
    iteracompute,
    make_llm,
    provider_by_name,
)
from dsh_py.llm.base import LlmRequestError
from dsh_py.llm.base import LlmRequestError
from dsh_py.orchestration.router import RouteDecision, classify_task, pick_tier
from dsh_py.orchestration.planned import RunConfig


@pytest.mark.parametrize("probs,expected", [
    ({"easy": 0.9, "medium": 0.1, "hard": 0.0}, "easy"),
    ({"easy": 0.6, "medium": 0.3, "hard": 0.1}, "medium"),   # 0.4 mass above easy -> escalate
    ({"easy": 0.0, "medium": 0.55, "hard": 0.45}, "hard"),
    ({"easy": 0.0, "medium": 0.65, "hard": 0.35}, "medium"),  # 0.35 above medium: stay
    ({"easy": 0.0, "medium": 0.8, "hard": 0.2}, "medium"),
])
def test_pick_tier(probs, expected):
    assert pick_tier(probs) == expected


def test_pick_tier_escalates_at_most_one_level_above_jev():
    # Observed live: "Vẽ biểu đồ nhịp tim hôm nay" -> easy 0.58 / hard 0.40.
    probs = {"easy": 0.58, "medium": 0.02, "hard": 0.40}
    assert pick_tier(probs) == "hard"
    assert pick_tier(probs, "easy") == "medium"
    assert pick_tier({"easy": 0.0, "medium": 0.2, "hard": 0.8}, "hard") == "hard"


def _jev_response(probs):
    return {
        "model": "typesafe/jev-1.13-20260917",
        "answers": {
            "tier": {"type": "choice", "choice": max(probs, key=probs.get), "confidence": 0.8, "probabilities": probs},
        },
        "usage": {"cost": 0.00002},
    }


async def test_classify_sends_questions_and_parses_answer():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        assert req.url.path == "/api/alpha/decisions"
        return httpx.Response(200, json=_jev_response({"easy": 0.05, "medium": 0.9, "hard": 0.05}))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        d = await classify_task("Đếm số bước trong imu.csv", "k", workspace_files=["imu.csv"], client=client)
    assert d.tier == "medium" and d.jev_tier == "medium" and d.cost == 0.00002
    assert set(seen["questions"]) == {"tier"}
    assert seen["state"]["files_in_workspace"] == ["imu.csv"]


async def test_jev_key_is_not_overridden_by_configured_laya(monkeypatch):
    import dsh_py.orchestration.router as router

    monkeypatch.setenv("LAYA_MODEL_PATH", "/weights/laya")
    monkeypatch.setattr(router, "_laya_agent", lambda path: pytest.fail("Laya must be fallback only"))
    response = _jev_response({"easy": 1.0, "medium": 0.0, "hard": 0.0})
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=response)
    )) as client:
        decision = await classify_task("x", "jev-key", client=client)

    assert decision.tier == "easy"
    assert decision.model == response["model"]


async def test_jev_runtime_failure_falls_back_to_laya(monkeypatch):
    import dsh_py.orchestration.router as router

    class FakeLaya:
        def predict(self, state, questions):
            return {"answers": {"tier": {"choice": "medium", "confidence": 1.0}}}

    monkeypatch.setenv("LAYA_MODEL_PATH", "/weights/laya")
    monkeypatch.setattr(router, "_laya_agent", lambda path: FakeLaya())
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(503, text="Jev unavailable")
    )) as client:
        decision = await classify_task("x", "jev-key", client=client)

    assert decision.tier == "medium"
    assert decision.model == "laya"
    assert decision.error is None


async def test_classify_failure_defaults_to_medium():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401, text="bad key"))) as client:
        d = await classify_task("x", "bad", client=client)
    assert d.tier == "medium" and "401" in d.error


async def test_openrouter_stream_reasoning_cost_model_and_midstream_error():
    body = (
        ": OPENROUTER PROCESSING\n\n"
        'data: {"model":"deepseek/deepseek-v4-pro","choices":[{"delta":{"reasoning":"think"}}]}\n\n'
        'data: {"model":"deepseek/deepseek-v4-pro","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
        'data: {"model":"deepseek/deepseek-v4-pro","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"cost":0.001}}\n\n'
        "data: [DONE]\n\n"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body.encode()))) as c:
        events = [e async for e in DeepSeekAdapter(api_key="k", client=c).stream(LlmRequest(model="m", messages=[]))]
    assert any(e.type == "reasoning-delta" and e.text == "think" for e in events)
    usage = next(e for e in events if e.type == "usage")
    assert usage.cost == 0.001 and usage.model == "deepseek/deepseek-v4-pro"

    err = 'data: {"error":{"code":502,"message":"upstream down"},"choices":[{"delta":{},"finish_reason":"error"}]}\n\n'
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=err.encode()))) as c:
        with pytest.raises(LlmRequestError, match="upstream down"):
            await DeepSeekAdapter(api_key="k", client=c).complete(LlmRequest(model="m", messages=[]))


def _text(t: str) -> LlmResponse:
    return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": t}]})


async def test_runner_easy_skips_planning_and_uses_one_direct_agent(tmp_path, monkeypatch):
    calls = []
    tier = "easy"

    async def fake_classify(task, key, **kw):
        return RouteDecision(tier=tier, jev_tier=tier, probabilities={tier: 1.0})

    async def fake_complete(self, req: LlmRequest):
        system = req.messages[0]["content"]
        calls.append({"model": req.model, "tools": [t["name"] for t in req.tools or []], "system": system,
                      "max_tokens": req.max_tokens})
        return _text("done")

    monkeypatch.setattr(runner, "classify_task", fake_classify)
    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task("analyse", provider=fake_provider(), tier="easy", workspace=tmp_path,
                                   config=RunConfig(output_policy=False))

    assert result.tier == tier and result.answer == "done"
    assert result.error is None
    assert result.session[0].type == "route/decision"
    executor = calls[0]
    assert executor["model"] == TEST_MODELS[tier]
    levels = runner.health_prompts.LEVELS
    assert all(call["system"].startswith(levels[tier]) for call in calls)
    assert all(levels[t] not in call["system"] for call in calls for t in levels if t != tier)
    assert len(calls) == 1 and result.state.plan.nodes == []
    assert "You are the planner" not in executor["system"]
    assert executor["max_tokens"] == 512
    assert "Do not narrate" in executor["system"]
    node = result.state.nodes["direct"]
    assert node.agent == "general_agent" and node.status == "done" and node.tools == []


async def test_runner_medium_skips_planning_but_uses_medium_policy(tmp_path, monkeypatch):
    calls = []

    async def fake_complete(self, req: LlmRequest):
        calls.append({"model": req.model, "tools": [t["name"] for t in req.tools or []],
                      "system": req.messages[0]["content"], "max_tokens": req.max_tokens})
        return _text("supported answer")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task("compare the periods", provider=fake_provider(), tier="medium",
                                   workspace=tmp_path, config=RunConfig(output_policy=False))

    assert result.state.ok and result.answer == "supported answer"
    assert result.state.budget.llm_calls == 1 and result.state.plan.nodes == []
    assert len(calls) == 1 and calls[0]["model"] == TEST_MODELS["medium"]
    assert calls[0]["system"].startswith(runner.health_prompts.LEVELS["medium"])
    assert calls[0]["max_tokens"] == 768
    assert "You are the planner" not in calls[0]["system"]
    assert result.state.nodes["direct"].agent == "general_agent"


def test_providers(monkeypatch):
    local = local_qwen()
    assert local.base_url == "http://127.0.0.1:8080/v1" and local.max_parallel == 1
    assert set(local.models) == set(ROLES) and len(set(local.models.values())) == 1


def test_iteracompute_provider_reads_key_and_uses_qwen38_without_hardcoded_secret(monkeypatch):
    monkeypatch.delenv("ITERACOMPUTE_API_KEY", raising=False)
    monkeypatch.setenv("itera_api_key", "test-itera-key")
    monkeypatch.delenv("ITERACOMPUTE_API_KEYS", raising=False)
    monkeypatch.delenv("SDK_AGENT_API_KEYS", raising=False)
    monkeypatch.delenv("ITERACOMPUTE_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ITERACOMPUTE_MAX_PARALLEL", raising=False)
    monkeypatch.delenv("ITERACOMPUTE_THINKING", raising=False)
    monkeypatch.delenv("ITERACOMPUTE_THINKING_TOKENS", raising=False)

    provider = iteracompute()

    assert provider.name == "iteracompute"
    assert provider.base_url == "https://api.iteracompute.com/v1"
    assert set(provider.models.values()) == {"qwen/qwen3.8-27b"}
    assert provider.context_window == 131072
    # the model thinks before replying (hidden reasoning), with its own allowance on top of the reply cap
    assert provider.extra_body == {"reasoning_effort": "low"} and provider.thinking_tokens == 4096
    assert provider.max_tokens == 2048 and provider.max_parallel == 2
    assert provider_by_name("itera") == provider
    monkeypatch.setenv("ITERACOMPUTE_THINKING", "off")
    off = iteracompute()
    assert off.extra_body == {"reasoning_effort": "none"} and off.thinking_tokens == 0


def test_iteracompute_provider_requires_key(monkeypatch):
    monkeypatch.delenv("ITERACOMPUTE_API_KEY", raising=False)
    monkeypatch.delenv("ITERA_API_KEY", raising=False)
    monkeypatch.delenv("itera_api_key", raising=False)
    with pytest.raises(ValueError, match="IteraCompute API key"):
        iteracompute()


@pytest.mark.asyncio
async def test_role_output_cap_is_applied_without_exceeding_provider_limit(monkeypatch):
    provider = LlmProvider(
        name="test", base_url="http://test/v1", api_key="k",
        models=dict.fromkeys(ROLES, "model"), max_tokens=600,
    )
    seen = []

    async def complete(self, request):
        seen.append(request.max_tokens)
        return _text("done")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    client = ResilientLlmClient([provider])
    await client.for_role("easy", max_tokens=512)([], [], None)
    await client.for_role("medium", max_tokens=768)([], [], None)

    assert seen == [512, 600]


@pytest.mark.asyncio
async def test_resilient_client_falls_back_provider_and_opens_circuit(monkeypatch):
    primary = LlmProvider(
        name="primary", base_url="http://primary/v1", api_key="p",
        models=dict.fromkeys(ROLES, "primary-a"),
        model_chains={role: ("primary-a", "primary-b") for role in ROLES},
    )
    fallback = LlmProvider(
        name="local", base_url="http://local/v1", api_key="l",
        models=dict.fromkeys(ROLES, "local-model"), max_parallel=1,
        context_window=32768, max_tokens=1024,
    )
    calls = []
    events = []

    async def complete(self, request):
        calls.append((self.base_url, request.model))
        if self.base_url == primary.base_url:
            raise LlmRequestError("HTTP 429: quota exhausted")
        return _text("local ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    client = ResilientLlmClient(
        [primary, fallback], event_sink=events.append, cooldown_seconds=60,
    )
    llm = client.for_role("easy")

    first = await llm([], [], None)
    second = await llm([], [], None)

    assert first.message["content"][0]["text"] == second.message["content"][0]["text"] == "local ok"
    # a spent quota belongs to the key, not the model: primary's only key is skipped for every model
    assert calls == [
        (primary.base_url, "primary-a"),
        (fallback.base_url, "local-model"),
        (fallback.base_url, "local-model"),
    ]
    assert llm.context_window == 32768
    assert llm.max_output_tokens == 1024
    assert any(e["provider"] == "primary" and e["outcome"] == "failure" for e in events)
    assert any(e["provider"] == "primary" and e.get("reason") == "key_spent" for e in events)
    assert events[-1]["provider"] == "local" and events[-1]["outcome"] == "success"


@pytest.mark.asyncio
async def test_resilient_client_does_not_hide_nonretryable_request_errors(monkeypatch):
    primary = LlmProvider(
        name="primary", base_url="http://primary/v1", api_key="p",
        models=dict.fromkeys(ROLES, "primary-model"),
    )
    fallback = LlmProvider(
        name="local", base_url="http://local/v1", api_key="l",
        models=dict.fromkeys(ROLES, "local-model"),
    )
    calls = []

    async def complete(self, request):
        calls.append(self.base_url)
        raise LlmRequestError("HTTP 400: invalid request")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    llm = ResilientLlmClient([primary, fallback]).for_role("easy")

    with pytest.raises(LlmRequestError, match="invalid request"):
        await llm([], [], None)
    assert calls == [primary.base_url]


async def test_removed_jev_route_fails_before_executor_llm(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LAYA_MODEL_PATH", raising=False)
    executor_calls = []

    async def complete(self, req):
        executor_calls.append(1)
        return _text("done")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    with pytest.raises(ValueError, match="Jev routing has been removed"):
        await runner.run_task("x", provider=local_qwen(), workspace=tmp_path, routing="jev")
    assert executor_calls == []


async def test_easy_direct_run_fills_the_shared_run_state(tmp_path, monkeypatch):
    async def complete(self, req):
        return _text("done")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task("How many steps today?", provider=fake_provider(), tier="easy", workspace=tmp_path)
    state = result.state
    assert state.input.tier == "easy" and state.input.task == "How many steps today?"
    assert state.input.clock.startswith("Current local date and time")
    assert state.answer == "done" and state.ok and state.budget.llm_calls == 1
    assert state.plan.nodes == [] and list(state.nodes) == ["direct"] and state.withheld == ""


async def test_easy_run_loop_budget_is_a_state_failure(tmp_path, monkeypatch):
    async def complete(self, req):            # direct agent keeps calling the same tool forever
        return LlmResponse(message={"role": "assistant", "content": [{
            "type": "tool-call", "id": "c", "name": "get_window", "arguments": '{"metric": "steps"}'}]})

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task("loop", provider=fake_provider(), tier="easy", workspace=tmp_path,
                                   config=runner.RunConfig(max_llm_calls=3))
    # The first failure gets one bounded self-healing model turn. Repeating the
    # exact failed call is then denied and the final call must conclude.
    assert not result.state.ok and "direct agent stopped" in result.error
    assert result.state.budget.llm_calls <= 3 and result.state.nodes["direct"].status == "failed"
    # Both attempts remain in the audit trace; the second is denied by the
    # repeated-call guard before the tool body can execute.
    assert result.state.nodes["direct"].tools == ["get_window", "get_window"]


async def test_runner_ignores_external_router_keys_and_uses_lead(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "jev-key")
    monkeypatch.setenv("LAYA_MODEL_PATH", "/weights/laya")
    route_keys, executor_prompts = [], []

    async def classify(task, key, **kw):
        route_keys.append(key)
        return RouteDecision(tier="easy", model="laya")

    async def complete(self, req):
        executor_prompts.append(req.messages[0]["content"])
        return _text("done")

    monkeypatch.setattr(runner, "classify_task", classify)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task("x", provider=local_qwen(), workspace=tmp_path)
    assert result.tier == "lead" and result.decision["model"] == "lead"
    assert route_keys == [] and len(executor_prompts) == 1
    assert "Tiers:" not in executor_prompts[0]


async def test_runner_never_calls_external_router_even_with_keys(tmp_path, monkeypatch):
    route_keys = []

    async def classify(task, key, **kw):
        route_keys.append(key)
        return RouteDecision(tier="easy", model="router")

    async def complete(self, req):
        return _text("done")

    monkeypatch.setattr(runner, "classify_task", classify)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setenv("OPENROUTER_API_KEY", "jev-key")
    monkeypatch.setenv("LAYA_MODEL_PATH", "/weights/laya")
    await runner.run_task("first", provider=local_qwen(), workspace=tmp_path)

    monkeypatch.delenv("OPENROUTER_API_KEY")
    await runner.run_task("second", provider=local_qwen(), workspace=tmp_path)

    assert route_keys == []


async def test_runner_rejects_removed_jev_route_even_with_keys(tmp_path, monkeypatch):
    executor_calls = []

    async def classify(task, key, **kw):
        return RouteDecision(tier="medium", error="Jev failed; Laya failed")

    async def complete(self, req):
        executor_calls.append(1)
        return _text("done")

    monkeypatch.setenv("OPENROUTER_API_KEY", "jev-key")
    monkeypatch.setattr(runner, "classify_task", classify)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)

    with pytest.raises(ValueError, match="Jev routing has been removed"):
        await runner.run_task("x", provider=local_qwen(), workspace=tmp_path, routing="jev")
    assert executor_calls == []


async def test_laya_answers_in_jevs_shape(monkeypatch):
    import dsh_py.orchestration.router as router
    asked = {}

    class FakeLaya:
        def predict(self, state, questions):
            asked.update(questions)
            return {"answers": {"tier": {"choice": "hard", "confidence": 0.8},
                                "safe": {"choice": "true", "confidence": 0.9}}}

    monkeypatch.setenv("LAYA_MODEL_PATH", "/weights")
    monkeypatch.setattr(router, "_laya_agent", lambda path: FakeLaya())
    qs = {"tier": router.QUESTIONS["tier"],
          "safe": {"type": "noul", "instructions": "Safe?", "criteria": {"true": "yes", "false": "no"}}}
    body = await router.jev_decide({"question": "x"}, qs, "laya")
    assert asked["safe"]["type"] == "choice"                                # noul asked as a two-way choice
    tier = body["answers"]["tier"]
    assert tier["choice"] == "hard" and abs(tier["probabilities"]["hard"] - 0.8) < 1e-9
    assert abs(sum(tier["probabilities"].values()) - 1) < 1e-9
    assert abs(body["answers"]["safe"]["noul"] - 0.9) < 1e-9 and body["model"] == "laya"
    decision = await router.classify_task({"question": "x"}, "laya")
    assert decision.tier == "hard" and decision.model == "laya" and decision.error is None


# --- answer completion and degradation ---------------------------------------------------------------------

def _mc_task() -> str:
    from tests.fixtures import TEST_MODELS, fake_provider, daily, make_input
    return make_input({"RHR": daily(28, lambda i: 60.0)})


async def test_multiple_choice_run_without_answer_line_gets_one_answer_only_call(tmp_path, monkeypatch):
    calls = []

    async def fake_complete(self, req: LlmRequest):
        calls.append(req)
        return _text("Mean RHR is 60 bpm." if len(calls) == 1 else "Answer: A")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task(_mc_task(), provider=fake_provider(), tier="easy", workspace=tmp_path,
                                   config=RunConfig(output_policy=False))

    assert result.state.choice == "A" and len(calls) == 2
    last = json.dumps(calls[-1].messages)
    assert calls[-1].tools == [] and "Mean RHR is 60 bpm." in last and "=== SENSOR DATA" not in last
    assert any(getattr(e, "stage", "") == "answer/completed" for e in result.session)


async def test_answer_completion_never_guesses_without_findings(tmp_path, monkeypatch):
    calls = []

    async def fake_complete(self, req: LlmRequest):
        calls.append(req)
        return _text("")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task(_mc_task(), provider=fake_provider(), tier="easy", workspace=tmp_path,
                                   config=RunConfig(output_policy=False))

    assert result.state.choice is None and len(calls) == 1


async def test_failed_planner_degrades_to_direct_execution(tmp_path, monkeypatch):
    systems = []

    async def fake_complete(self, req: LlmRequest):
        system = req.messages[0]["content"]
        systems.append(system)
        if "You are the planner" in system:
            return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": "To determine"}]},
                               finish_reason="max_tokens")
        return _text("Answer: A\nMean RHR is 60 bpm.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task(_mc_task(), provider=fake_provider(), tier="hard", workspace=tmp_path,
                                   config=RunConfig(output_policy=False))

    assert result.state.choice == "A" and result.state.failure is None
    assert "direct" in result.state.nodes
    assert any(getattr(e, "stage", "") == "plan/degraded" for e in result.session)


async def test_transient_provider_error_is_retried_once_on_the_same_model(monkeypatch):
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k", models=dict.fromkeys(ROLES, "m"))
    calls = []

    async def complete(self, request):
        calls.append(request.model)
        if len(calls) == 1:
            raise LlmRequestError("provider error: IteraCompute stream ended before completion")
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr("dsh_py.llm.providers.TRANSIENT_RETRY_DELAY", 0)
    reply = await ResilientLlmClient([provider]).for_role("easy")([], [], None)

    assert calls == ["m", "m"] and reply.message["content"][0]["text"] == "ok"


@pytest.mark.parametrize("status", [502, 503, 504])
async def test_gateway_errors_are_retried_once_on_the_same_model(monkeypatch, status):
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k", models=dict.fromkeys(ROLES, "m"))
    calls = []

    async def complete(self, request):
        calls.append(request.model)
        if len(calls) == 1:
            raise LlmRequestError(f'HTTP {status}: {{"error":{{"message":"gateway"}}}}')
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr("dsh_py.llm.providers.TRANSIENT_RETRY_DELAY", 0)
    await ResilientLlmClient([provider]).for_role("easy")([], [], None)
    assert calls == ["m", "m"]



@pytest.mark.asyncio
async def test_thinking_allowance_is_added_on_top_of_the_reply_cap(monkeypatch):
    """Hidden reasoning counts against max_tokens: without its own allowance a 512-token reply cap would end the
    call while the model is still thinking."""
    provider = LlmProvider(name="t", base_url="http://test/v1", api_key="k", models=dict.fromkeys(ROLES, "m"),
                           max_tokens=2048, thinking_tokens=4096)
    seen = []

    async def complete(self, request):
        seen.append(request.max_tokens)
        return _text("done")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    client = ResilientLlmClient([provider])
    await client.for_role("easy", max_tokens=512)([], [], None)
    await client.for_role("hard")([], [], None)
    assert seen == [512 + 4096, 2048 + 4096]


# --- API key rotation --------------------------------------------------------------------------------------

def test_iteracompute_uses_the_key_list_shared_with_the_sdk_runner(monkeypatch):
    """Like run_sdk_agents.py: the comma-separated list is the key pool; a single key only when there is none."""
    monkeypatch.delenv("ITERACOMPUTE_API_KEY", raising=False)
    monkeypatch.delenv("ITERA_API_KEY", raising=False)
    monkeypatch.delenv("ITERACOMPUTE_API_KEYS", raising=False)
    monkeypatch.setenv("itera_api_key", "k0")
    monkeypatch.setenv("SDK_AGENT_API_KEYS", "k1, k2,k1")
    assert iteracompute().api_keys == ("k1", "k2")
    monkeypatch.setenv("ITERACOMPUTE_API_KEYS", "k3")
    assert iteracompute().api_keys == ("k3",)
    monkeypatch.delenv("ITERACOMPUTE_API_KEYS")
    monkeypatch.delenv("SDK_AGENT_API_KEYS")
    assert iteracompute().api_keys == ("k0",)


@pytest.mark.asyncio
async def test_a_key_out_of_quota_is_replaced_by_the_next_and_stays_out(monkeypatch):
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "_SPENT_KEYS", set())
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k1", models=dict.fromkeys(ROLES, "m"),
                           extra_api_keys=("k2", "k3"))
    used = []

    async def complete(self, request):
        used.append(self.api_key)
        if self.api_key == "k1":
            raise LlmRequestError('HTTP 402: {"error":{"message":"Monthly token quota exhausted"}}')
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    events = []
    reply = await ResilientLlmClient([provider], event_sink=events.append).for_role("easy")([], [], None)
    assert reply.message["content"][0]["text"] == "ok" and used == ["k1", "k2"]
    assert not any("k1" in json.dumps(e) for e in events)          # keys never reach the logs
    await ResilientLlmClient([provider]).for_role("easy")([], [], None)   # a later run skips the spent key
    assert used == ["k1", "k2", "k2"]


@pytest.mark.asyncio
async def test_when_every_key_is_spent_the_error_says_quota_exhausted(monkeypatch):
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "_SPENT_KEYS", set())
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k1", models=dict.fromkeys(ROLES, "m"),
                           extra_api_keys=("k2",))

    async def complete(self, request):
        raise LlmRequestError("HTTP 401: invalid_api_key")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    with pytest.raises(LlmRequestError, match="quota exhausted") as error:
        await ResilientLlmClient([provider]).for_role("easy")([], [], None)
    assert "k1" not in str(error.value) and "k2" not in str(error.value)


@pytest.mark.asyncio
async def test_a_plain_rate_limit_does_not_spend_the_key(monkeypatch):
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "_SPENT_KEYS", set())
    monkeypatch.setattr(providers, "TRANSIENT_RETRY_DELAY", 0)
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k1", models=dict.fromkeys(ROLES, "m"),
                           extra_api_keys=("k2",))
    used = []

    async def complete(self, request):
        used.append(self.api_key)
        if len(used) == 1:
            raise LlmRequestError("HTTP 429: rate limit, retry later")
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    await ResilientLlmClient([provider]).for_role("easy")([], [], None)
    # the limited key rests and the next serves; it is never marked spent
    assert used == ["k1", "k2"] and providers._SPENT_KEYS == set()


# --- thinking only where decisions are made ----------------------------------------------------------------

def _thinking_provider():
    return LlmProvider(name="itera", base_url="http://test/v1", api_key="k", models=dict.fromkeys(ROLES, "m"),
                       max_tokens=2048, thinking_tokens=4096, extra_body={"reasoning_effort": "low"},
                       thinking_off_body={"reasoning_effort": "none"})


async def test_only_the_planner_and_the_writer_think(tmp_path, monkeypatch):
    seen = []
    plan = json.dumps({"tasks": [{"id": "rhr", "agent": "cardio_agent", "instructions": "Measure mean rhr.",
                                  "must_report": ["mean rhr"], "depends_on": []}]})

    async def fake_complete(self, req: LlmRequest):
        system = req.messages[0]["content"]
        role = ("planner" if "You are the planner" in system else
                "writer" if "All tasks of the validated plan have finished" in system else "node")
        seen.append((role, self.extra_body.get("reasoning_effort"), req.max_tokens))
        if role == "planner":
            return _text(plan)
        if role == "writer":
            return _text("Answer: A\nMean RHR 60 bpm.")
        return _text("CONCLUSION: mean rhr 60 bpm\nEVIDENCE: summarize rhr mean 60 bpm")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    await runner.run_task(_mc_task(), provider=_thinking_provider(), tier="hard", workspace=tmp_path,
                          config=RunConfig(output_policy=False))
    by_role = {role: (effort, cap) for role, effort, cap in seen}
    assert by_role["planner"] == ("low", 2048 + 4096) and by_role["writer"] == ("low", 2048 + 4096)
    assert by_role["node"] == ("none", 2048)


async def test_direct_answers_do_not_think(tmp_path, monkeypatch):
    seen = []

    async def fake_complete(self, req: LlmRequest):
        seen.append((self.extra_body.get("reasoning_effort"), req.max_tokens))
        return _text("Answer: A\nMean RHR 60 bpm.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    await runner.run_task(_mc_task(), provider=_thinking_provider(), tier="easy", workspace=tmp_path,
                          config=RunConfig(output_policy=False))
    assert seen and all(effort == "none" and cap == 512 for effort, cap in seen)


async def test_each_agent_run_keeps_a_compact_trace_of_its_tool_calls(tmp_path, monkeypatch):
    calls = []

    async def fake_complete(self, req: LlmRequest):
        calls.append(req)
        if len(calls) == 1:
            return LlmResponse(message={"role": "assistant", "content": [
                {"type": "tool-call", "id": "c1", "name": "summarize", "arguments": json.dumps({"metric": "rhr"})}]})
        return _text("Answer: A\nMean RHR 60 bpm.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task(_mc_task(), provider=fake_provider(), tier="easy", workspace=tmp_path,
                                   config=RunConfig(output_policy=False))
    trace = result.state.nodes["direct"].trace
    call = next(t for t in trace if "call" in t)
    assert call["call"] == "summarize" and '"rhr"' in call["args"]
    assert any("result" in t and '"mean"' in t["result"] for t in trace)
    assert any(t.get("end") == "completed" for t in trace) and any("say" in t for t in trace)


async def test_run_python_really_executes_on_the_users_data(tmp_path, monkeypatch):
    """Without this, 'python' could resolve to nothing (or the Windows Store alias) and every computation failed."""
    monkeypatch.delenv("DSH_PYTHON_DIR", raising=False)
    calls = []
    code = "import json; d = json.load(open('data.json')); print(round(sum(d['rhr'].values()) / len(d['rhr']), 1))"

    async def fake_complete(self, req: LlmRequest):
        calls.append(req)
        if len(calls) == 1:
            return LlmResponse(message={"role": "assistant", "content": [
                {"type": "tool-call", "id": "c1", "name": "run_python", "arguments": json.dumps({"code": code})}]})
        return _text("Answer: A\nMean RHR 60 bpm.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", fake_complete)
    result = await runner.run_task(_mc_task(), provider=fake_provider(), tier="easy", workspace=tmp_path,
                                   config=RunConfig(output_policy=False))
    output = next(t["result"] for t in result.state.nodes["direct"].trace if "result" in t)
    assert '"exit_code": 0' in output and "60.0" in output


@pytest.mark.asyncio
async def test_a_rate_limited_key_rests_while_the_next_key_serves(monkeypatch):
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "TRANSIENT_RETRY_DELAY", 0)
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k1", models=dict.fromkeys(ROLES, "m"),
                           extra_api_keys=("k2",))
    used = []

    async def complete(self, request):
        used.append(self.api_key)
        if self.api_key == "k1":
            raise LlmRequestError('HTTP 429: {"error":{"message":"Your free model account token rate limit is '
                                  'exceeded; retry shortly.","code":"free_model_tpm_limit"}}')
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    client = ResilientLlmClient([provider])
    await client.for_role("easy")([], [], None)
    await ResilientLlmClient([provider]).for_role("easy")([], [], None)   # k1 still resting: k2 serves directly
    assert used == ["k1", "k2", "k2"] and providers._SPENT_KEYS == set()


@pytest.mark.asyncio
async def test_when_every_key_rests_the_call_waits_for_the_first_to_return(monkeypatch):
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "KEY_REST_SECONDS", 0.05)
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="k1", models=dict.fromkeys(ROLES, "m"))
    used = []

    async def complete(self, request):
        used.append(self.api_key)
        if len(used) == 1:
            raise LlmRequestError("HTTP 429: rate limit exceeded; retry shortly")
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    reply = await ResilientLlmClient([provider]).for_role("easy")([], [], None)
    assert reply.message["content"][0]["text"] == "ok" and used == ["k1", "k1"]


@pytest.mark.parametrize("message", [
    'HTTP 429: {"error":{"message":"Your free model account monthly token limit is exceeded; it resets next month.","code":"free_model_monthly_limit"}}',
    "HTTP 403: monthly quota reached for this key",
    "You have used all tokens for this month",
])
def test_any_monthly_limit_spends_the_key(message):
    from dsh_py.llm.providers import key_spent, rate_limited
    assert key_spent(LlmRequestError(message)) and not rate_limited(LlmRequestError(message))


def test_a_per_minute_limit_is_not_a_monthly_one():
    from dsh_py.llm.providers import key_spent, rate_limited
    tpm = LlmRequestError('HTTP 429: {"error":{"message":"Your free model account token rate limit is exceeded; '
                          'retry shortly.","code":"free_model_tpm_limit"}}')
    assert rate_limited(tpm) and not key_spent(tpm)


@pytest.mark.asyncio
async def test_switching_keys_is_announced_without_the_key(monkeypatch, capsys):
    provider = LlmProvider(name="itera", base_url="http://test/v1", api_key="secret-1",
                           models=dict.fromkeys(ROLES, "m"), extra_api_keys=("secret-2",))

    async def complete(self, request):
        if self.api_key == "secret-1":
            raise LlmRequestError("HTTP 429: monthly token limit exceeded")
        return _text("ok")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    await ResilientLlmClient([provider]).for_role("easy")([], [], None)
    err = capsys.readouterr().err
    assert "key 1/2 spent" in err and "switching to key 2/2" in err and "secret" not in err
