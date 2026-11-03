"""The lead agent only thinks and plans: it has no tools, and every request becomes a DAG plan whose size
fits the request (one task for a narrow one, parallel and dependent tasks for a broad one)."""

from __future__ import annotations

import json

import pytest

from dsh_py import prompts as hp
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.llm import DeepSeekAdapter
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.dag import PlanError
from dsh_py.orchestration.lead import fallback_plan, plan_assumptions, validate_lead_plan
from dsh_py.orchestration.planned import RunConfig
from dsh_py.runner import run_task
from dsh_py.wearable.tools import WEARABLE_TOOLS
from tests.fixtures import fake_provider


def _text(value: str) -> LlmResponse:
    return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": value}]})


ONE_TASK = ("ASSUMPTIONS: 'recently' = the last 28 days\n"
            "TASK: movement\nAGENT: activity_agent\nDEPENDS ON: none\n"
            "QUESTION: Measure the movement pattern over the last 28 days.\nPURPOSE: It is the whole answer.")


def test_lead_prompt_is_one_mode_generic_and_explains_dag_execution():
    template = hp.LEAD.template
    for needed in ("ASSUMPTIONS:", "TASK:", "PURPOSE:", "$agents"):
        assert needed in template
    lowered = template.lower()
    assert "self" not in lowered.split() and "mode:" not in lowered       # one mode only
    assert "same time" in lowered and "depends on:" not in lowered          # all lead tasks run in parallel
    assert "one task" in lowered                                           # plan size fits the request
    assert not [tool for tool in WEARABLE_TOOLS if tool in template]       # tools describe themselves
    rendered = hp.LEAD.substitute(agents=ha.catalog_text())
    assert "$agents" not in rendered and "activity_agent" in rendered


def test_assumptions_line_is_read_from_the_plan():
    assert plan_assumptions(ONE_TASK) == "'recently' = the last 28 days"
    assert plan_assumptions("TASK: x\nAGENT: activity_agent") == "none"


@pytest.mark.asyncio
async def test_lead_has_no_tools_and_a_narrow_request_becomes_one_task(tmp_path, monkeypatch):
    seen, decided = [], []

    async def complete(self, req):
        system = req.messages[0]["content"]
        seen.append((system, req.tools))
        if "All tasks of the plan have finished" in json.dumps(req.messages[-1]["content"], ensure_ascii=False):
            decided.append(json.dumps(req.messages, ensure_ascii=False))
            return _text("Your movement was steady.")
        if "You are the lead agent" in system:
            return _text(ONE_TASK)
        if "activity_agent" in system:
            return _text("CONCLUSION: Movement was steady.\nEVIDENCE: daily steps were consistent.")
        return _text("Your movement was steady.")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task("How active have I been recently?", provider=fake_provider(), workspace=tmp_path,
                            config=RunConfig(output_policy=False))
    lead_calls = [tools for system, tools in seen if "You are the lead agent" in system]
    assert lead_calls and all(not tools for tools in lead_calls)          # the lead only thinks and plans
    assert len(result.state.plan.nodes) == 1 and result.state.assumptions == "'recently' = the last 28 days"
    assert result.state.answer == "Your movement was steady."
    # one chat: the lead decides with its own request and plan still in the conversation
    assert len(decided) == 1 and "How active have I been recently?" in decided[0] and "TASK:" in decided[0]
    assert result.state.budget.llm_calls == 3                            # lead, worker, writer


@pytest.mark.asyncio
async def test_lead_dependencies_are_dropped_so_tasks_run_in_parallel(tmp_path, monkeypatch):
    reply = ("ASSUMPTIONS: none\n"
             "TASK: sleep\nAGENT: sleep_agent\nDEPENDS ON: none\nQUESTION: Measure sleep.\nPURPOSE: One side.\n"
             "TASK: heart\nAGENT: cardio_agent\nDEPENDS ON: none\nQUESTION: Measure heart.\nPURPOSE: Other side.\n"
             "TASK: link\nAGENT: correlation_agent\nDEPENDS ON: sleep, heart\n"
             "QUESTION: Relate sleep and heart.\nPURPOSE: Combine both.")
    captured = {}

    async def complete(self, req):
        return _text(reply)

    async def planned(state, **kwargs):
        captured["plan"] = kwargs["prepared_plan"]
        state.answer = "Combined."

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr("dsh_py.runner.run_planned", planned)
    await run_task("Does my sleep affect my heart?", provider=fake_provider(), workspace=tmp_path)
    deps = {node.id: node.depends_on for node in captured["plan"]}
    assert deps == {"sleep": (), "heart": (), "link": ()}   # lead tasks always run in parallel


@pytest.mark.parametrize("tail,problem", [
    ("AGENT: unknown_agent\nQUESTION: Find a pattern.\nPURPOSE: Explain it.", "not in the catalog"),
    ("AGENT: activity_agent\nQUESTION: Find a pattern.", "PURPOSE"),
    ("AGENT: activity_agent\nPURPOSE: Explain it.", "QUESTION"),
    ("AGENT: activity_agent\nDEPENDS ON: finding\nQUESTION: Find a pattern.\nPURPOSE: Explain it.",
     "depends on itself"),
])
def test_lead_plan_rejects_invalid_tasks(tail, problem):
    with pytest.raises(PlanError, match=problem):
        validate_lead_plan("TASK: finding\n" + tail, 5)


def test_lead_plan_enforces_configured_task_limit():
    blocks = "\n".join(f"TASK: task_{i}\nAGENT: activity_agent\nQUESTION: Find pattern {i}.\n"
                       f"PURPOSE: Explain finding {i}." for i in range(6))
    with pytest.raises(PlanError, match="1-5 tasks"):
        validate_lead_plan(blocks, 5)


def test_fallback_plan_is_still_a_plan():
    nodes = fallback_plan("How active have I been?")
    assert len(nodes) == 1 and nodes[0].agent == "code_agent" and "How active" in nodes[0].question


@pytest.mark.asyncio
async def test_invalid_plan_is_rewritten_once_then_a_one_task_fallback_plan_runs(tmp_path, monkeypatch):
    calls = 0
    invalid = "ASSUMPTIONS: none\nTASK: finding\nAGENT: activity_agent\nQUESTION: Find movement."
    captured = {}

    async def complete(self, req):
        nonlocal calls
        calls += 1
        return _text(invalid)

    async def planned(state, **kwargs):
        captured["plan"] = kwargs["prepared_plan"]
        state.answer = "Fallback answer."

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr("dsh_py.runner.run_planned", planned)
    result = await run_task("What happened?", provider=fake_provider(), workspace=tmp_path)
    assert calls == 2 and result.answer == "Fallback answer."
    assert [node.agent for node in captured["plan"]] == ["code_agent"]
    assert len([e for e in result.session.events if e.type == "pipeline/step" and e.stage == "plan/invalid"]) == 2
    assert any(e.type == "pipeline/step" and e.stage == "plan/fallback" for e in result.session.events)


def test_markdown_emphasis_around_an_agent_name_is_ignored():
    plan = ("TASK: quant_activity\n**AGENT:** ** activity_agent**\nDEPENDS ON: none\n"
            "QUESTION: Measure movement.\nPURPOSE: It answers the request.")
    nodes = validate_lead_plan(plan, 5)
    assert nodes[0].agent == "activity_agent"


def test_bold_labels_and_long_task_ids_still_parse():
    plan = ("**TASK: spearman_lead_lag_steps_active_burn_over_window**\n**AGENT:** correlation_agent\n"
            "**DEPENDS ON:** none\n**QUESTION:** Relate steps and burn.\n**PURPOSE:** It answers the request.\n"
            "**TASK: interpretation_of_the_spearman_lead_lag_result**\n**AGENT:** clinical_agent\n"
            "**DEPENDS ON:** spearman_lead_lag_steps_active_burn_over_window\n"
            "**QUESTION:** Explain the relationship.\n**PURPOSE:** It frames the answer.")
    first, second = validate_lead_plan(plan, 5)
    assert first.depends_on == () and second.depends_on == () and len(first.id) <= 32


@pytest.mark.asyncio
async def test_a_server_failure_while_planning_is_not_mistaken_for_a_bad_plan(tmp_path, monkeypatch):
    from dsh_py.llm.base import LlmRequestError
    import dsh_py.llm.providers as providers
    monkeypatch.setattr(providers, "TRANSIENT_RETRY_DELAY", 0)

    async def complete(self, req):
        raise LlmRequestError("HTTP 500: IteraCompute encountered an internal error")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await run_task("What happened?", provider=fake_provider(), workspace=tmp_path)
    assert not any(e.type == "pipeline/step" and e.stage in ("plan/invalid", "plan/fallback") for e in result.session.events)
    assert result.state.failure and "internal error" in result.state.failure
