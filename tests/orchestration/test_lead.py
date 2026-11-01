"""Lead routing is decided by the first executor response, not an external tier call."""

from __future__ import annotations

import pytest

from dsh_py import prompts as hp
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.llm import DeepSeekAdapter
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.lead import parse_lead_reply
from dsh_py.runner import run_task
from tests.fixtures import fake_provider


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
