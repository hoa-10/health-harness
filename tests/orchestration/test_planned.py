"""Delegated tasks (planned.run_tasks) and the code-level checks of the final answer."""

from __future__ import annotations

import asyncio
import json

import pytest

import dsh_py.runner as runner
from dsh_py.engine.session.log import SessionLog
from dsh_py.engine.tools import ToolRegistry
from dsh_py.llm import DeepSeekAdapter, LlmRequest
from dsh_py.orchestration import agents as ha
from dsh_py.orchestration.planned import (RunConfig, TaskNode, agent_problems, check_node_reply,
                                          deterministic_output_problems, run_tasks, task_message,
                                          unsupported_numbers)
from dsh_py.state import Budget, RunInput, RunState
from tests.fixtures import call, daily, delegate, fake_provider, make_input, reply, role_of, tool_results


def new_state(tmp_path, task: str = "Analyse my health this month") -> RunState:
    return RunState(
        input=RunInput(task=task, clock="Current local date and time: 2026-10-31 12:00 (Saturday).",
                       workspace=str(tmp_path.resolve()), decision={"tier": "lead"}),
        budget=Budget(max_llm_calls=20, max_seconds=60))


def scripted(replies: dict[str, list[str]], seen: list[tuple[str, str]]):
    """A worker LLM fake: replies per agent (by system prompt), popped in order."""
    async def llm(messages, tools, signal):
        system = messages[0]["content"]
        agent = next(a for a in ha.AGENTS if system.startswith(f"You are {a}"))
        seen.append((agent, json.dumps(messages[-1]["content"], ensure_ascii=False)))
        await asyncio.sleep(0.01)
        return reply(replies[agent].pop(0))
    return llm


async def run(tmp_path, nodes, replies, findings=None, config=None):
    seen: list[tuple[str, str]] = []
    state = new_state(tmp_path)
    done = await run_tasks(state, nodes, session=SessionLog(), node_llm=scripted(replies, seen),
                           make_registry=lambda tools, node_id, metrics: ToolRegistry(),
                           config=config or RunConfig(), findings=findings)
    return state, done, seen


# --- running delegated tasks ------------------------------------------------

async def test_tasks_run_in_parallel_and_every_outcome_is_committed_to_the_state(tmp_path):
    nodes = [TaskNode("d1_steps", "activity_agent", "Measure steps.", "one side"),
             TaskNode("d1_heart", "cardio_agent", "Measure rhr.", "other side")]
    state, done, seen = await run(tmp_path, nodes, {
        "activity_agent": ["CONCLUSION: 8420 steps a day\nEVIDENCE: query_metric mean 8420"],
        "cardio_agent": ["CONCLUSION: rhr 61.4 bpm"]})
    assert [ns.id for ns in done] == ["d1_steps", "d1_heart"] and all(ns.ok for ns in done)
    assert state.nodes["d1_steps"].conclusion == "CONCLUSION: 8420 steps a day\nEVIDENCE: query_metric mean 8420"
    assert state.plan.nodes == [{"id": "d1_steps", "agent": "activity_agent", "question": "Measure steps.",
                                 "purpose": "one side"},
                                {"id": "d1_heart", "agent": "cardio_agent", "question": "Measure rhr.",
                                 "purpose": "other side"}]
    assert [h["attempt"] for h in state.plan.history] == [1]
    assert all(ns.seconds is not None and ns.attempts == 1 for ns in done)


def test_the_request_comes_first_so_every_task_shares_the_prefix():
    a = task_message(TaskNode("a", "activity_agent", "Measure steps.", "why"), "REQUEST", "[F1] mean 60")
    b = task_message(TaskNode("b", "cardio_agent", "Measure rhr."), "REQUEST")
    prefix = "The user's request and supplied data:\nREQUEST\n\nYOUR TASK: "
    assert a.startswith(prefix) and b.startswith(prefix)
    assert "WHY THE LEAD NEEDS IT: why" in a and "FINDINGS YOU BUILD ON" in a and "[F1] mean 60" in a
    assert "FINDINGS" not in b and "WHY" not in b


async def test_an_empty_reply_is_retried_once(tmp_path):
    state, done, seen = await run(tmp_path, [TaskNode("h", "cardio_agent", "Measure rhr.")],
                                  {"cardio_agent": ["", "CONCLUSION: rhr 61.4 bpm"]})
    assert done[0].ok and done[0].attempts == 2 and "gave no usable reply" in seen[1][1]


async def test_missing_data_is_kept_without_a_retry_and_shown_to_the_lead(tmp_path):
    from dsh_py.orchestration.planned import conclusion_block
    state, done, _ = await run(tmp_path, [TaskNode("h", "cardio_agent", "Measure rhr and hrv.")],
                               {"cardio_agent": ["CONCLUSION: rhr 61.4 bpm\nMissing: HRV - not recorded"]})
    assert done[0].ok and done[0].attempts == 1 and done[0].missing == ["HRV - not recorded"]
    assert "NOT DELIVERED: HRV - not recorded" in conclusion_block(done[0])


async def test_a_task_that_delivers_nothing_is_failed(tmp_path):
    _, done, _ = await run(tmp_path, [TaskNode("h", "cardio_agent", "Measure hrv.")],
                           {"cardio_agent": ["Missing: HRV - not recorded"]})
    assert not done[0].ok and done[0].status == "failed"


# --- task rules ----------------------------------------------------------------

def test_a_task_asking_an_agent_for_metrics_outside_its_scope_is_a_problem():
    problems = agent_problems([TaskNode("stress", "activity_agent", "Describe the avg_stress_level trajectory."),
                               TaskNode("steps", "activity_agent", "Describe daily steps over the window.")])
    assert any("stress" in p and "activity_agent" in p and "avg_stress_level" in p for p in problems)
    assert not any("'steps'" in p for p in problems)


def test_a_specialist_task_on_an_unrecorded_metric_is_a_problem():
    problems = agent_problems([TaskNode("s", "cardio_agent", "avg_stress_level trajectory over the window"),
                               TaskNode("c", "correlation_agent", "avg_stress_level estimated from linked signals")],
                              frozenset({"avg_stress_level"}))
    assert len(problems) == 1 and "'s'" in problems[0] and "cardio_agent cannot measure" in problems[0]


# --- checks -------------------------------------------------------------------

def test_unsupported_numbers():
    facts = json.dumps([{"value": 61.37, "statement": "Mean resting HR"}, {"value": 8432, "statement": "Steps"}])
    assert unsupported_numbers("Nhịp tim nghỉ 61,4 bpm, 8.432 bước, 3 ngày.", facts) == []
    assert unsupported_numbers("Resting HR was 75 bpm.", facts) == ["75"]


def test_check_node_reply(tmp_path):
    assert check_node_reply("  \n", tmp_path)[0] is None
    parsed, problems = check_node_reply("Mean 60 bpm.\nMissing: No HRV", tmp_path)
    assert parsed["report"] and parsed["missing"] == ["No HRV"] and problems == []   # missing data is no retry reason
    assert any("does not exist" in p for p in check_node_reply("Mean 60 bpm.\nArtifact: charts/x.png", tmp_path)[1])


def test_deterministic_output_gate_blocks_diagnosis_and_prescription():
    assert deterministic_output_problems("You have heart disease (61.4 bpm).")
    assert deterministic_output_problems("Start taking 10 mg of medication.")
    assert deterministic_output_problems("Bạn bị bệnh tim; hãy tăng liều thuốc.")
    assert deterministic_output_problems("Resting heart rate averaged 61.4 bpm.") == []


def test_worker_conclusions_are_parsed_from_their_labels():
    r = ha.parse_worker_reply("Called a tool.\nCONCLUSION: low fitness\nEVIDENCE: rhr 74 bpm (top third)\n"
                              "- steps 4200 a day (bottom third)\nMissing: none - all delivered")
    assert r["status"] == "complete" and r["conclusion"] == "low fitness" and "4200" in r["evidence"]
    assert ha.parse_worker_reply("x\nMissing: No HRV records")["missing"] == ["No HRV records"]


# --- through the runner ---------------------------------------------------------

async def test_each_delegated_task_gets_its_agents_tools_metrics_and_sandbox(tmp_path, monkeypatch):
    wearable = make_input({"Steps": daily(60, lambda i: 6000 + 50 * i), "RHR": daily(60, lambda i: 60 + i % 5)})
    tools_seen: dict[str, set[str]] = {}
    node_results: dict[str, list[str]] = {}

    async def complete(self, req: LlmRequest):
        system = req.messages[0]["content"]
        role = role_of(system)
        if role == "lead":
            if not tool_results(req.messages):
                return delegate({"id": "steps", "agent": "activity_agent", "question": "Do steps."},
                                {"id": "link", "agent": "code_agent", "question": "Do link."})
            return reply("Measured.\nAnswer: A")
        if role == "review":
            return reply('{"status": "pass", "issues": []}')
        node = "steps" if system.startswith("You are activity_agent") else "link"
        tools_seen[node] = {t["name"] for t in req.tools or []}
        if not tool_results(req.messages):
            # activity_agent reaches outside its domain; code_agent writes a file with Python
            return call("cohort_position", {"metric": "rhr"}) if node == "steps" else \
                call("run_python", {"code": "open('out.txt', 'w').write('ok')"})
        node_results[node] = tool_results(req.messages)
        return reply("CONCLUSION: done")

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task(wearable, provider=fake_provider(), workspace=tmp_path,
                                   config=RunConfig(max_parallel=1))
    assert result.state.ok, result.error
    assert tools_seen["steps"] == set(ha.AGENTS["activity_agent"].tools)         # its own tool set
    assert tools_seen["link"] == set(ha.AGENTS["code_agent"].tools)
    assert result.state.nodes["d1_steps"].tools == ["cohort_position"]           # the state records the calls
    assert result.state.nodes["d1_link"].tools == ["run_python"]
    assert "outside this agent's permitted metrics" in node_results["steps"][0]  # domain = permission
    assert (tmp_path / "work" / "d1_link" / "out.txt").is_file()                # wrote inside its own sandbox


async def test_the_llm_budget_ends_the_run_with_a_failure(tmp_path, monkeypatch):
    async def complete(self, req):
        return call("analyze_metric", {"metric": "rhr", "analyses": ["summary"]}, call_id=str(len(req.messages)))

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task(make_input({"RHR": daily(28, lambda i: 60.0)}), provider=fake_provider(),
                                   workspace=tmp_path, config=RunConfig(max_llm_calls=3))
    assert not result.state.ok and "budget" in result.state.failure and result.state.budget.llm_calls == 3


@pytest.mark.parametrize("value", [0, -1])
def test_run_config_rejects_non_positive_task_limits(value):
    with pytest.raises(ValueError):
        RunConfig(max_tasks=value)
