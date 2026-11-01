"""Lead routing is decided by the first executor response, not an external tier call."""

from __future__ import annotations

import pytest

from dsh_py import prompts as hp
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.llm import DeepSeekAdapter
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.lead import parse_lead_reply, validate_lead_plan
from dsh_py.orchestration.dag import PlanError
from dsh_py.orchestration.planned import RunConfig
from dsh_py.runner import run_task
from tests.fixtures import daily, fake_provider, make_input


def _text(value: str) -> LlmResponse:
    return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": value}]})


def test_lead_prompt_is_generic_and_injects_agent_catalog():
    template = hp.LEAD.template
    assert "MODE: SELF | PLAN" in template
    assert "PURPOSE:" in template
    assert "$agents" in template
    assert not any(name in template for name in ha.AGENTS[ha.GENERAL].tools)
    rendered = hp.LEAD.substitute(agents=ha.catalog_text(False))
    assert "$agents" not in rendered and "activity_agent" in rendered


def test_lead_reply_parsing_defaults_to_self_when_mode_is_absent_or_invalid():
    assert parse_lead_reply("MODE: PLAN - two areas\nASSUMPTIONS: none").mode == "PLAN"
    assert parse_lead_reply("MODE: SELF - simple\nASSUMPTIONS: dates inclusive").assumptions == "dates inclusive"
    for reply in ("I can answer.", "MODE: OTHER - unclear\nASSUMPTIONS: none"):
        parsed = parse_lead_reply(reply)
        assert parsed.mode == "SELF" and parsed.warning


@pytest.mark.asyncio
async def test_default_lead_self_uses_one_call_without_jev_or_level_prompt(tmp_path, monkeypatch):
    seen = []

    async def no_jev(*args, **kwargs):
        pytest.fail("default lead routing must not call Jev or Laya")

    async def complete(self, req):
        seen.append(req)
        return _text("MODE: SELF - a focused request\nASSUMPTIONS: none\nA concise answer.")

    monkeypatch.setattr("dsh_py.runner.classify_task", no_jev)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task("What does the data show?", provider=fake_provider(), workspace=tmp_path)
    assert result.state.mode == "SELF" and result.answer.endswith("A concise answer.")
    assert result.state.plan.nodes == [] and result.state.budget.llm_calls == 1
    assert len(seen) == 1
    assert "MODE: SELF | PLAN" in seen[0].messages[0]["content"]
    assert all(level not in seen[0].messages[0]["content"] for level in hp.LEVELS.values())


@pytest.mark.asyncio
async def test_lead_plan_passes_two_validated_tasks_without_second_planner(tmp_path, monkeypatch):
    seen = []
    reply = ("MODE: PLAN - two independent areas\nASSUMPTIONS: none\n"
             "TASK: movement\nAGENT: activity_agent\nDEPENDS ON: none\n"
             "QUESTION: Measure the movement pattern.\nPURPOSE: Explain activity.\n"
             "TASK: heart\nAGENT: cardio_agent\nDEPENDS ON: none\n"
             "QUESTION: Measure the heart pattern.\nPURPOSE: Explain cardiovascular state.")

    async def complete(self, req):
        seen.append(req)
        return _text(reply)

    async def planned(state, **kwargs):
        assert kwargs["prepared_plan"] is not None
        assert len(kwargs["prepared_plan"]) == 2
        state.plan.nodes = [{"id": node.id} for node in kwargs["prepared_plan"]]
        state.answer = "Combined findings."

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr("dsh_py.runner.run_planned", planned)
    result = await run_task("Compare my activity and heart pattern.", provider=fake_provider(), workspace=tmp_path)
    assert result.state.mode == "PLAN" and result.state.answer == "Combined findings."
    assert len(seen) == 1  # lead decided and planned in the same call
    assert len(result.state.plan.nodes) == 2


@pytest.mark.parametrize("tail,problem", [
    ("AGENT: unknown_agent\nQUESTION: Find a pattern.\nPURPOSE: Explain it.", "not in the catalog"),
    ("AGENT: activity_agent\nQUESTION: Find a pattern.", "PURPOSE"),
    ("AGENT: activity_agent\nPURPOSE: Explain it.", "QUESTION"),
    ("AGENT: activity_agent\nDEPENDS ON: finding\nQUESTION: Find a pattern.\nPURPOSE: Explain it.",
     "depends on itself"),
])
def test_lead_plan_rejects_invalid_tasks(tail, problem):
    with pytest.raises(PlanError, match=problem):
        validate_lead_plan("TASK: finding\n" + tail, 5, False)


def test_lead_plan_enforces_configured_task_limit():
    blocks = "\n".join(f"TASK: task_{i}\nAGENT: activity_agent\nQUESTION: Find pattern {i}.\n"
                       f"PURPOSE: Explain finding {i}." for i in range(6))
    with pytest.raises(PlanError, match="1-5 tasks"):
        validate_lead_plan(blocks, 5, False)


@pytest.mark.asyncio
async def test_plan_reply_never_executes_accidental_tool_call(tmp_path, monkeypatch):
    reply = "MODE: PLAN - delegate\nASSUMPTIONS: none\nTASK: finding\nAGENT: activity_agent\nQUESTION: Measure movement.\nPURPOSE: Explain movement."

    async def complete(self, req):
        return LlmResponse(message={"role": "assistant", "content": [
            {"type": "text", "text": reply},
            {"type": "tool-call", "id": "c1", "name": "get_window", "arguments": '{"metric":"steps"}'},
        ]})

    async def planned(state, **kwargs):
        state.answer = "Combined answer."

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr("dsh_py.runner.run_planned", planned)
    result = await run_task("Summarize my pattern", provider=fake_provider(), workspace=tmp_path)
    assert result.state.mode == "PLAN"
    assert not any(event.type == "tool/call" for event in result.session.events)


@pytest.mark.asyncio
async def test_plan_executes_worker_and_writer_without_planner(tmp_path, monkeypatch):
    systems = []
    reply = "MODE: PLAN - delegate\nASSUMPTIONS: none\nTASK: finding\nAGENT: activity_agent\nQUESTION: Measure movement.\nPURPOSE: Explain movement."

    async def complete(self, req):
        system = req.messages[0]["content"]
        systems.append(system)
        if "lead agent" in system:
            return _text(reply)
        if "activity_agent" in system:
            return _text("CONCLUSION: The movement pattern is steady.\nEVIDENCE: Repeated readings are consistent.")
        return _text("The movement pattern is steady.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task("Summarize my movement", provider=fake_provider(), workspace=tmp_path,
                            config=RunConfig(output_policy=False))
    assert result.state.mode == "PLAN" and result.state.answer == "The movement pattern is steady."
    assert result.state.budget.llm_calls == 3  # lead, worker, writer; no planner
    assert not any("You are the planner" in system for system in systems)


@pytest.mark.asyncio
async def test_self_keeps_tool_call_in_the_same_react_turn(tmp_path, monkeypatch):
    calls = 0

    async def complete(self, req):
        nonlocal calls
        calls += 1
        if calls == 1:
            return LlmResponse(message={"role": "assistant", "content": [
                {"type": "text", "text": "MODE: SELF - one measurement\nASSUMPTIONS: none"},
                {"type": "tool-call", "id": "c1", "name": "get_window", "arguments": '{"metric":"steps"}'},
            ]})
        return _text("The recorded movement was measured.\nAnswer: A")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    task = make_input({"Steps": daily(35, lambda i: 3000 + i)})
    result = await run_task(task, provider=fake_provider(), workspace=tmp_path)
    assert result.state.mode == "SELF" and result.state.choice == "A"
    assert calls == 2 and result.state.nodes["lead"].tools == ["get_window"]


@pytest.mark.asyncio
async def test_invalid_plan_replans_once_then_falls_back_to_self(tmp_path, monkeypatch):
    calls = 0
    invalid = "MODE: PLAN - delegate\nASSUMPTIONS: none\nTASK: finding\nAGENT: activity_agent\nQUESTION: Find movement."

    async def complete(self, req):
        nonlocal calls
        calls += 1
        return _text(invalid if calls < 3 else "MODE: SELF - no valid plan\nASSUMPTIONS: none\nA safe answer.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task("What happened?", provider=fake_provider(), workspace=tmp_path)
    assert calls == 3 and result.state.mode == "SELF" and result.answer == "A safe answer."
    assert len([e for e in result.session.events if e.type == "pipeline/step" and e.stage == "plan/invalid"]) == 2
    assert any(e.type == "pipeline/step" and e.stage == "lead/mode" and e.data.get("mode") == "SELF"
               for e in result.session.events)


@pytest.mark.asyncio
async def test_jev_key_does_not_implicitly_enable_legacy_router(tmp_path, monkeypatch):
    async def unexpected_route(*args, **kwargs):
        raise AssertionError("Jev must be opt-in via routing='jev'")

    async def complete(self, req):
        return _text("MODE: SELF - direct\nASSUMPTIONS: none\nDone.")

    monkeypatch.setattr("dsh_py.runner.classify_task", unexpected_route)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task("Summarize this", provider=fake_provider(), jev_api_key="unused", workspace=tmp_path)
    assert result.state.mode == "SELF" and result.answer == "Done."


@pytest.mark.asyncio
async def test_legacy_jev_routing_is_not_available(tmp_path):
    with pytest.raises(ValueError, match="Jev routing has been removed"):
        await run_task("Summarize this", provider=fake_provider(), routing="jev", workspace=tmp_path)
