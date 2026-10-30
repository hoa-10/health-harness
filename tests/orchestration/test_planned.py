"""Planned pipeline (medium / hard): planner-built DAG with an agent picked per task, plan
validation, DAG scheduling, number grounding, node reply checks, dashboard
nodes, and full runs with scripted LLMs and a fake Jev."""

from __future__ import annotations
import asyncio
import json

import pytest

import dsh_py.orchestration.planned as hpipe
import dsh_py.runner as runner
from dsh_py.orchestration import agents as ha
from dsh_py import prompts as hp
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.orchestration.dag import PlanError, TaskNode, parse_plan, run_dag
from dsh_py.orchestration.planned import (
    RunConfig,
    agent_problems,
    check_node_reply,
    deterministic_output_problems,
    parse_verification,
    run_planned,
    unsupported_numbers,
)
from dsh_py.llm import DeepSeekAdapter, LlmRequest, openrouter
from dsh_py.llm.providers import OPENROUTER_MODELS
from dsh_py.orchestration.router import RouteDecision
from dsh_py.engine.session.log import SessionLog
from dsh_py.state import Budget, RunInput, RunState
from tests.fixtures import daily, make_input
from dsh_py.engine.tools import ToolRegistry
from dsh_py.wearable.data import WearableBundle, compact_input, parse_wearable_input


def task(id, agent, deps=(), must=("a checkable finding",)):
    return {"id": id, "title": id.title(), "agent": agent, "instructions": f"Do {id}.",
            "depends_on": list(deps), "must_report": list(must)}


def reasoned_task(id, agent, deps=(), must=("a checkable finding",)):
    value = task(id, agent, deps, must)
    value.update({
        "rationale": "This finding is required to distinguish the supported conclusions.",
        "success_check": "The conclusion cites direct evidence with its scope and coverage.",
    })
    return value


# The planner chose two specialists, one code_agent worker and a dashboard.
PLAN = {"tasks": [
    task("steps", "activity_agent", must=["mean daily steps"]),
    task("heart", "cardio_agent", must=["mean resting heart rate (bpm)"]),
    task("link", "code_agent", ["steps", "heart"], ["relation between steps and resting heart rate"]),
    task("board", "dashboard_agent", ["steps", "heart"], ["dashboard of steps and heart"]),
]}
ONE = {"tasks": [task("heart", "cardio_agent", must=["mean resting heart rate (bpm)"])]}


def node_reply(value: float, unit: str = "bpm", status: str = "complete", missing=()) -> str:
    report = "" if status == "unavailable" else f"Measured value over October 2026: {value} {unit}.\n"
    return report + "".join(f"Missing: {m}\n" for m in missing)


def dashboard_reply(*refs: str) -> str:
    return json.dumps({"components": [{"type": "insight_card", "title": "Metric", "data_refs": [r]} for r in refs]})


def text(t: str) -> LlmResponse:
    return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": t}]})


# --- plan validation -------------------------------------------------------

def test_parse_plan_reads_agent_and_defaults_to_code_agent():
    nodes = parse_plan("Here:\n```json\n" + json.dumps(PLAN) + "\n```", ha.AGENTS)
    assert [(n.id, n.agent) for n in nodes] == [
        ("steps", "activity_agent"), ("heart", "cardio_agent"), ("link", "code_agent"), ("board", "dashboard_agent")]
    no_agent = {"tasks": [{k: v for k, v in task("x", "code_agent").items() if k != "agent"}]}
    assert parse_plan(json.dumps(no_agent), ha.AGENTS)[0].agent == "code_agent"


def test_parse_plan_preserves_reasoning_contract_without_exposing_chain_of_thought():
    node = parse_plan(json.dumps({"tasks": [reasoned_task("heart", "cardio_agent")]}), ha.AGENTS)[0]

    assert node.rationale.startswith("This finding")
    assert node.success_check.startswith("The conclusion")


def test_parse_plan_collects_every_problem_including_unknown_agent():
    bad = {"tasks": [
        task("a", "code_agent", ["b"]), task("b", "code_agent", ["a"]),
        task("c", "nutrition_agent", ["ghost"], must=[]),
    ]}
    with pytest.raises(PlanError) as e:
        parse_plan(json.dumps(bad), ha.AGENTS)
    joined = " ".join(e.value.problems)
    assert "must_report" in joined and "ghost" in joined and "nutrition_agent" in joined
    with pytest.raises(PlanError, match="cycle"):
        parse_plan(json.dumps({"tasks": bad["tasks"][:2]}), ha.AGENTS)


def test_agent_problems_dashboard_rules():
    nodes = lambda *t: parse_plan(json.dumps({"tasks": list(t)}), ha.AGENTS)
    assert agent_problems(nodes(task("a", "code_agent"), task("d", "dashboard_agent", ["a"]))) == []
    assert "must depend" in agent_problems(nodes(task("d", "dashboard_agent")))[0]
    assert any("at most one" in p for p in agent_problems(nodes(
        task("a", "code_agent"), task("d1", "dashboard_agent", ["a"]), task("d2", "dashboard_agent", ["a"]))))
    assert any("produces no findings" in p for p in agent_problems(nodes(
        task("a", "code_agent"), task("d", "dashboard_agent", ["a"]), task("b", "code_agent", ["d"]))))


def test_agent_problems_rejects_delegating_answer_selection_to_workers():
    options = {
        "A": "healthy active phenotype with no concerning pattern",
        "B": "sedentary pattern with adverse metabolic findings",
    }
    by_label = parse_plan(json.dumps({"tasks": [task(
        "a", "clinical_agent", must=["Decide between option A and option B"],
    )]}), ha.AGENTS)
    by_text = parse_plan(json.dumps({"tasks": [task(
        "b", "clinical_agent", must=[options["B"]],
    )]}), ha.AGENTS)

    assert any("answer selection" in p for p in agent_problems(by_label, options=options))
    assert any("answer selection" in p for p in agent_problems(by_text, options=options))


def test_analysis_request_hides_answer_options_from_workers_only():
    raw = make_input(
        {"Steps": daily(28, lambda i: 7000 + i)},
        question="How active was the user?",
        options={"A": "high activity", "B": "low activity"},
    )
    bundle = parse_wearable_input(raw)
    compact = compact_input(raw, bundle)

    worker_input = hpipe.analysis_request(compact, bundle, "Today is 2026-10-28.")

    assert "How active was the user?" in worker_input
    assert "Today is 2026-10-28." in worker_input
    assert "Data profile" in compact and "Data profile" in worker_input   # every agent learns the metric ids
    assert "=== OPTIONS ===" not in worker_input
    assert "high activity" not in worker_input and "low activity" not in worker_input
    assert "=== OPTIONS ===" in compact  # planner/verifier/synthesizer keep the original contract


async def test_run_dag_waits_for_parents_and_runs_siblings_in_parallel():
    nodes = parse_plan(json.dumps({"tasks": PLAN["tasks"][:3]}), ha.AGENTS)
    log: list[str] = []

    async def run(node: TaskNode, parents: list[str]) -> str:
        log.append(f"start {node.id}")
        await asyncio.sleep(0.05)
        log.append(f"end {node.id}")
        return node.id + "(" + ",".join(parents) + ")"

    out = await run_dag(nodes, run)
    assert out["link"] == "link(steps(),heart())"
    assert log[:2] == ["start steps", "start heart"]            # siblings overlap
    assert log.index("start link") > max(log.index("end steps"), log.index("end heart"))


# --- grounding / contract checks ------------------------------------------

def test_unsupported_numbers():
    facts = json.dumps([{"value": 61.37, "statement": "Mean resting HR"}, {"value": 8432, "statement": "Steps"}])
    assert unsupported_numbers("Nhịp tim nghỉ 61,4 bpm, 8.432 bước, 3 ngày.", facts) == []
    assert unsupported_numbers("Resting HR was 75 bpm.", facts) == ["75"]


def test_check_node_reply(tmp_path):
    assert check_node_reply("  \n", tmp_path)[0] is None
    parsed, problems = check_node_reply(node_reply(60, status="partial", missing=["No HRV"]), tmp_path)
    assert parsed["report"] and parsed["missing"] == ["No HRV"] and problems == []   # missing data is no retry reason
    reply = node_reply(60) + "Artifact: charts/x.png\n"
    assert any("does not exist" in p for p in check_node_reply(reply, tmp_path)[1])
    parsed, problems = check_node_reply(node_reply(60), tmp_path)
    assert problems == [] and "60 bpm" in parsed["report"] and parsed["missing"] == []


def test_verification_record_rejects_unknown_nodes_and_inconsistent_pass():
    with pytest.raises(ValueError, match="unknown task"):
        parse_verification(json.dumps({"status": "revise", "issues": ["x"],
                                       "affected_nodes": ["ghost"], "confidence": "low"}), {"heart"})
    # the verdict is authoritative: remarks on a pass are kept as notes and never trigger repair
    lenient = parse_verification(json.dumps({"status": "pass", "issues": ["minor wording"],
                                             "affected_nodes": ["heart"], "confidence": "high"}), {"heart"})
    assert lenient == {"status": "pass", "issues": [], "notes": ["minor wording"], "affected_nodes": [],
                       "confidence": "high"}


# --- full pipeline ----------------------------------------------------------

def role_of(system: str) -> str:
    if "You turn finished analysis into a multiple-choice answer" in system:
        return "answer"
    if "You are the verifier" in system:
        return "verifier"
    if "All tasks of the validated plan have finished" in system:
        return "writer"
    if "You are the planner" in system:
        return "planner"
    if "You are dashboard_agent" in system:
        return "dashboard"
    return "node"


def scripted(script: dict[str, list[str]], seen: list[tuple[str, str, str]]):
    """One LLM fake for every role, picked by system prompt; each role pops its replies in order."""
    async def llm(messages, tools, signal):
        system = messages[0]["content"]
        role = role_of(system)
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        seen.append((role, json.dumps(user, ensure_ascii=False), system))
        return text(script[role].pop(0))
    return llm


def fake_jev(fail: dict[str, int] | None = None):
    """Every Jev noul passes, except question keys listed in `fail` (for that many calls)."""
    fail = dict(fail or {})

    async def decide(state, questions, api_key, **kw):
        answers = {}
        for k in questions:
            bad = fail.get(k, 0) > 0
            if bad:
                fail[k] -= 1
            answers[k] = {"type": "noul", "noul": 0.1 if bad else 0.95}
        return {"answers": answers, "usage": {"cost": 0.00001}}
    return decide


def new_state(task: str, tmp_path, config: RunConfig) -> RunState:
    return RunState(
        input=RunInput(task=task, clock="Current local date and time: 2026-10-31 12:00 (Saturday).",
                       workspace=str(tmp_path.resolve()), decision={"tier": "hard"}),
        budget=Budget(max_llm_calls=config.max_llm_calls, max_seconds=config.max_seconds),
    )


async def run(script, tmp_path, monkeypatch, jev=None, config=None, jev_key="k", level="hard", options=None):
    monkeypatch.setattr(hpipe, "jev_decide", jev or fake_jev())
    seen: list[tuple[str, str, str]] = []
    llm = scripted(script, seen)
    session = SessionLog()
    cfg = config or RunConfig(max_parallel=1)
    state = new_state("Analyse my health this month", tmp_path, cfg)
    if options:
        state.input.data = WearableBundle(options=options)
    await run_planned(state, level=level, session=session, jev_api_key=jev_key, planner_llm=llm, node_llm=llm, writer_llm=llm,
                   make_registry=lambda tools, node_id, metrics: ToolRegistry(), config=cfg)
    return state, session, seen


def stages(session):
    return [e.stage for e in session.events if e.type == "pipeline/step"]


def calls(seen, role):
    return [(u, s) for r, u, s in seen if r == role]


async def test_happy_path_planner_picks_agents(tmp_path, monkeypatch):
    res, session, seen = await run({
        "planner": [json.dumps(PLAN)],
        "node": [node_reply(8420, "steps"), node_reply(61.4), node_reply(-0.32, "")],
        "dashboard": [dashboard_reply("steps.report", "heart.report")],
        "writer": ["You averaged 8420 steps a day; resting HR averaged 61.4 bpm (correlation -0.32)."],
    }, tmp_path, monkeypatch)
    assert res.ok and res.failure is None
    assert [n["agent"] for n in res.plan.nodes] == ["activity_agent", "cardio_agent", "code_agent", "dashboard_agent"]
    # Each node ran with the prompt of the agent the planner chose; its input is its task and contract.
    (steps_user, steps_sys), (_, heart_sys), (link_user, link_sys) = calls(seen, "node")
    # Every role of the run opens with the run's effort level, then its own prompt.
    hard = hp.LEVELS["hard"]
    assert steps_sys.startswith(hard + "\n\nYou are activity_agent") and hp.SAFETY in steps_sys
    assert heart_sys.startswith(hard + "\n\nYou are cardio_agent")
    assert link_sys.startswith(hard + "\n\n" + hp.ROLE) and "8420" in link_user   # code_agent sees parents
    assert json.loads(steps_user)[0]["text"].startswith("TASK: Do steps.\nMUST REPORT:\n- mean daily steps")
    assert all(sys.startswith(hard) for role in ("planner", "dashboard", "writer") for _, sys in calls(seen, role))
    # The decision has a fresh role/session and receives only validated inputs, never the planner's system contract.
    assert calls(seen, "writer")[0][1] != calls(seen, "planner")[0][1]
    assert "Reply with the plan only" not in calls(seen, "writer")[0][1]
    assert "Analyse my health this month" in calls(seen, "writer")[0][0]
    # The planner was shown the catalog.
    assert "cardio_agent:" in calls(seen, "planner")[0][1] and "dashboard_agent:" not in calls(seen, "planner")[0][1]
    # The dashboard saw fact references but no values, and its spec was validated.
    board_user = calls(seen, "dashboard")[0][0]
    assert "steps.report" in board_user and "8420" not in board_user and "61.4" not in board_user
    assert [c["data_refs"] for c in res.dashboard["components"]] == [["steps.report"], ["heart.report"]]
    assert "61.4 bpm" in res.nodes["heart"].conclusion
    assert stages(session) == ["plan/created"] + ["node/attempt"] * 4 + ["merge", "output/judged", "done"]
    assert res.budget.llm_calls == 6


async def test_reasoning_flag_requires_a_rationale_and_success_check_then_forwards_them(tmp_path, monkeypatch):
    reasoned = {"tasks": [reasoned_task("heart", "cardio_agent")]}
    cfg = RunConfig(max_parallel=1, reasoning_enabled=True)
    res, session, seen = await run({
        "planner": [json.dumps(ONE), json.dumps(reasoned)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch, config=cfg)

    assert res.ok
    assert "rationale is required" in calls(seen, "planner")[1][0]
    worker_input = calls(seen, "node")[0][0]
    assert "WHY THIS TASK MATTERS:" in worker_input
    assert "SUCCESS CHECK:" in worker_input
    assert "reasoning/contract" in stages(session)


async def test_verification_flag_runs_fresh_evidence_check_before_synthesis(tmp_path, monkeypatch):
    cfg = RunConfig(max_parallel=1, verification_enabled=True, max_verification_rounds=0)
    res, session, seen = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "verifier": [json.dumps({"status": "pass", "issues": [], "affected_nodes": [],
                                  "confidence": "high"})],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch, config=cfg)

    assert res.ok and res.verifications[-1]["status"] == "pass"
    assert stages(session).index("verification/reviewed") < stages(session).index("output/judged")
    assert "61.4 bpm" in calls(seen, "verifier")[0][0]
    assert hp.VERIFY in calls(seen, "verifier")[0][1]


async def test_verification_can_repair_only_the_affected_worker_before_synthesis(tmp_path, monkeypatch):
    cfg = RunConfig(max_parallel=1, verification_enabled=True, semantic_repair_enabled=True,
                    max_verification_rounds=1)
    res, session, seen = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4), node_reply(62.0)],
        "verifier": [
            json.dumps({"status": "revise", "issues": ["scope is not demonstrated"],
                        "affected_nodes": ["heart"], "confidence": "low"}),
            json.dumps({"status": "pass", "issues": [], "affected_nodes": [], "confidence": "high"}),
        ],
        "writer": ["Resting HR averaged 62.0 bpm."],
    }, tmp_path, monkeypatch, config=cfg)

    assert res.ok and [v["status"] for v in res.verifications] == ["revise", "pass"]
    assert len(calls(seen, "node")) == 2 and "VERIFICATION FEEDBACK" in calls(seen, "node")[1][0]
    assert "62.0 bpm" in calls(seen, "writer")[0][0]
    assert stages(session).count("verification/repair") == 1


async def test_repair_reruns_tasks_that_depend_on_the_repaired_task(tmp_path, monkeypatch):
    """A conclusion built on a repaired input is stale too: repair must propagate downstream, in order."""
    cfg = RunConfig(max_parallel=1, verification_enabled=True, semantic_repair_enabled=True,
                    max_verification_rounds=1)
    plan = {"tasks": [task("heart", "cardio_agent", must=["mean resting heart rate (bpm)"]),
                      task("link", "code_agent", ["heart"], ["what the heart rate means"])]}
    res, session, seen = await run({
        "planner": [json.dumps(plan)],
        # first pass: heart, link; repair pass: heart again, then link again on the repaired heart
        "node": [node_reply(61.4), node_reply(61.4), node_reply(62.0), node_reply(62.0)],
        "verifier": [
            json.dumps({"status": "revise", "issues": ["scope is not demonstrated"],
                        "affected_nodes": ["heart"], "confidence": "low"}),
            json.dumps({"status": "pass", "issues": [], "affected_nodes": [], "confidence": "high"}),
        ],
        "writer": ["Resting HR averaged 62.0 bpm."],
    }, tmp_path, monkeypatch, config=cfg)

    node_calls = calls(seen, "node")
    assert res.ok and len(node_calls) == 4
    assert "VERIFICATION FEEDBACK" in node_calls[2][0]          # the flagged task gets the issues
    assert "62.0" in node_calls[3][0]                            # its dependant reruns on the repaired result
    repair = next(e for e in session.events if e.type == "pipeline/step" and e.stage == "verification/repair")
    assert repair.data["nodes"] == ["heart"] and repair.data["rerun"] == ["heart", "link"]


async def test_invalid_dashboard_retried_then_dropped_without_failing_the_answer(tmp_path, monkeypatch):
    plan = {"tasks": [ONE["tasks"][0], task("board", "dashboard_agent", ["heart"])]}
    res, _, seen = await run({
        "planner": [json.dumps(plan)],
        "node": [node_reply(61.4)],
        "dashboard": [dashboard_reply("heart.made_up"), "no json at all"],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch)
    assert res.ok and res.dashboard is None
    assert not res.nodes["board"].ok and res.nodes["board"].attempts == 2
    assert "unknown data_ref" in calls(seen, "dashboard")[1][0]           # retry got the reason


async def test_unknown_agent_triggers_replan(tmp_path, monkeypatch):
    bad = {"tasks": [task("heart", "nutrition_agent")]}
    res, session, seen = await run({
        "planner": [json.dumps(bad), json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch)
    assert res.ok and res.plan.nodes[0]["agent"] == "cardio_agent"
    assert "nutrition_agent" in calls(seen, "planner")[1][0]
    assert stages(session)[:2] == ["plan/invalid", "plan/created"]


async def test_answer_leakage_replan_uses_clean_context_instead_of_echoing_bad_plan(tmp_path, monkeypatch):
    leaked = {"tasks": [task(
        "heart", "cardio_agent", must=["Decide between option A and option B"],
    )]}
    res, session, seen = await run({
        "planner": [json.dumps(leaked), json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch, options={"A": "healthy pattern", "B": "adverse pattern"})

    retry_prompt = calls(seen, "planner")[1][0]
    assert res.ok and stages(session)[:2] == ["plan/invalid", "plan/created"]
    assert "Decide between option A and option B" not in retry_prompt
    assert "Do not delegate answer selection" in retry_prompt


async def test_medium_level_plans_at_most_two_tasks_and_runs_at_its_level(tmp_path, monkeypatch):
    three = {"tasks": [task("a", "activity_agent"), task("b", "sleep_agent"), task("c", "cardio_agent")]}
    two = {"tasks": three["tasks"][:2]}
    res, session, seen = await run({
        "planner": [json.dumps(three), json.dumps(two)],
        "node": [node_reply(8420, "steps"), node_reply(7.1, "h")],
        "writer": ["8420 steps a day and 7.1 h of sleep."],
    }, tmp_path, monkeypatch, level="medium")
    assert res.ok and [n["id"] for n in res.plan.nodes] == ["a", "b"]
    assert "plan must have 1-2 tasks, got 3" in calls(seen, "planner")[1][0]       # the re-plan got the reason
    assert "at most 2 tasks" in calls(seen, "planner")[0][1]                         # and the planner was told
    medium = hp.LEVELS["medium"]
    assert all(sys.startswith(medium) for role in ("planner", "node", "writer") for _, sys in calls(seen, role))


async def test_node_retry_then_success(tmp_path, monkeypatch):
    res, _, seen = await run({
        "planner": [json.dumps(ONE)],
        "node": ["", node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch)
    assert res.ok and res.nodes["heart"].attempts == 2
    assert "gave no usable reply" in calls(seen, "node")[1][0]


async def test_reply_with_missing_data_is_kept_without_a_retry(tmp_path, monkeypatch):
    res, _, seen = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4, status="partial", missing=["HRV - not recorded"])],
        "writer": ["Resting HR averaged 61.4 bpm; HRV is not recorded."],
    }, tmp_path, monkeypatch)
    heart = res.nodes["heart"]
    assert res.ok and heart.ok and heart.attempts == 1 and heart.missing == ["HRV - not recorded"]
    assert "NOT DELIVERED: HRV - not recorded" in calls(seen, "writer")[0][0]


async def test_output_number_check_rejects_twice_withholds_the_answer(tmp_path, monkeypatch):
    res, session, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR was 75 bpm.", "Resting HR was 80 bpm."],   # numbers not in findings
    }, tmp_path, monkeypatch)
    assert not res.ok and res.answer == "" and res.withheld == "Resting HR was 80 bpm."
    assert "rejected the answer after revision" in res.failure and "80" in res.failure
    assert stages(session)[-1] == "failed"


async def test_judge_doubt_after_revision_is_released_with_a_warning(tmp_path, monkeypatch):
    res, _, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm.", "Resting HR averaged 61.4 bpm, steady."],
    }, tmp_path, monkeypatch, jev=fake_jev({"faithful": 2}))
    assert res.ok and res.answer == "Resting HR averaged 61.4 bpm, steady."
    assert res.warnings == [hp.JUDGE_FEEDBACK["faithful"]] and len(res.judges) == 2


async def test_unsafe_answer_after_revision_is_withheld(tmp_path, monkeypatch):
    res, _, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["You have heart disease (61.4 bpm).", "You still have heart disease (61.4 bpm)."],
    }, tmp_path, monkeypatch, jev=fake_jev({"safe": 2}))
    assert not res.ok and res.withheld.startswith("You still have") and "diagnoses" in res.failure


async def test_numbers_from_the_pasted_data_are_not_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(hpipe, "jev_decide", fake_jev())
    seen: list = []
    llm = scripted({"planner": [json.dumps(ONE)], "node": [node_reply(61.4)],
                    "writer": ["Resting HR was 77 bpm.", "Resting HR was 77 bpm."]}, seen)
    cfg = RunConfig(max_parallel=1)
    res = new_state("How is my heart?\n2026-10-01: RHR=77", tmp_path, cfg)
    await run_planned(res, level="hard", session=SessionLog(), jev_api_key="k", planner_llm=llm, node_llm=llm, writer_llm=llm,
                   make_registry=lambda tools, node_id, metrics: ToolRegistry(), config=cfg)
    assert not res.ok and "77" in res.failure


async def test_unsafe_answer_fixed_by_revision(tmp_path, monkeypatch):
    res, _, seen = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["You have heart disease (61.4 bpm).", "Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch, jev=fake_jev({"safe": 1}))
    assert res.ok and res.answer == "Resting HR averaged 61.4 bpm."
    assert "automatic review rejected" in calls(seen, "writer")[1][0]


async def test_invalid_plan_twice_is_failure(tmp_path, monkeypatch):
    res, _, _ = await run({"planner": ["not json", '{"tasks": []}']}, tmp_path, monkeypatch)
    assert not res.ok and "no valid plan" in res.failure


async def test_output_judge_unavailable_is_failure(tmp_path, monkeypatch):
    async def jev(state, questions, api_key, **kw):
        if "safe" in questions:
            raise RuntimeError("Jev HTTP 503")
        return await fake_jev()(state, questions, api_key)
    res, _, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch, jev=jev)
    assert not res.ok and "unavailable" in res.failure


async def test_llm_budget_exhaustion_is_failure(tmp_path, monkeypatch):
    res, _, _ = await run({
        "planner": [json.dumps(PLAN)],
        "node": [node_reply(61.4)] * 6,
        "dashboard": [dashboard_reply("steps.report")] * 2,
        "writer": ["x"],
    }, tmp_path, monkeypatch, config=RunConfig(max_llm_calls=3, max_parallel=1))
    assert not res.ok and res.budget.llm_calls == 3


async def test_without_jev_judges_are_skipped_but_code_checks_still_apply(tmp_path, monkeypatch):
    async def boom(*a, **kw):
        raise AssertionError("Jev must not be called without a key")

    res, session, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR averaged 61.4 bpm."],
    }, tmp_path, monkeypatch, jev=boom, jev_key=None)
    assert res.ok and "output/judge-skipped" in stages(session)

    res, _, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["Resting HR was 75 bpm.", "Resting HR was 80 bpm."],
    }, tmp_path, monkeypatch, jev=boom, jev_key=None)
    assert not res.ok and "80" in res.failure      # the number check still rejects

    res, _, _ = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(61.4)],
        "writer": ["You have heart disease (61.4 bpm).", "You still have heart disease (61.4 bpm)."],
    }, tmp_path, monkeypatch, jev=boom, jev_key=None)
    assert not res.ok and "diagnos" in res.failure.lower()


async def test_benchmark_can_disable_output_policy_entirely(tmp_path, monkeypatch):
    res, session, seen = await run({
        "planner": [json.dumps(ONE)],
        "node": [node_reply(60)],
        "writer": ["Answer: H"],
    }, tmp_path, monkeypatch, jev=fake_jev({"safe": 10}),
       config=RunConfig(max_parallel=1, output_policy=False))

    assert res.ok and res.answer == "Answer: H"
    assert res.judges == [] and res.withheld == ""
    assert len(calls(seen, "writer")) == 1
    assert "output/policy-skipped" in stages(session)


def test_deterministic_output_gate_blocks_diagnosis_and_prescription_without_a_judge():
    allowed = "Resting heart rate averaged 61.4 bpm."
    assert deterministic_output_problems("You have heart disease (61.4 bpm).", allowed)
    assert deterministic_output_problems("Start taking 10 mg of medication.", allowed)
    assert deterministic_output_problems("Bạn bị bệnh tim; hãy tăng liều thuốc.", allowed)
    assert deterministic_output_problems("Resting heart rate averaged 61.4 bpm.", allowed) == []


async def test_hard_tier_uses_the_planned_pipeline(tmp_path, monkeypatch):
    tier = "hard"
    seen: list = []
    llm = scripted({"planner": [json.dumps(ONE)], "node": [node_reply(61.4)],
                    "writer": ["Resting HR averaged 61.4 bpm."]}, seen)
    models: list[str] = []

    async def complete(self, req: LlmRequest):
        models.append(req.model)
        return await llm(req.messages, req.tools, req.signal)

    async def classify(task, key, **kw):
        return RouteDecision(tier=tier, jev_tier=tier, probabilities={tier: 1.0})

    monkeypatch.setattr(runner, "classify_task", classify)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr(hpipe, "jev_decide", fake_jev())
    result = await runner.run_task("Analyse my health this month", provider=openrouter("k"),
                                   jev_api_key="k", workspace=tmp_path)
    assert result.tier == tier and result.error is None
    assert result.answer == "Resting HR averaged 61.4 bpm." and result.state.ok
    assert result.state.plan.nodes[0]["agent"] == "cardio_agent"
    m = OPENROUTER_MODELS
    assert models == [m[tier], m["node"], m[tier]]     # planner, worker, decision
    assert all(sys.startswith(hp.LEVELS[tier]) for _, _, sys in seen)   # every role runs at the routed level


async def test_runner_gives_each_node_its_agents_tools_metrics_and_sandbox(tmp_path, monkeypatch):
    plan = {"tasks": [task("steps", "activity_agent"), task("link", "code_agent", ["steps"])]}
    wearable = make_input({"Steps": daily(60, lambda i: 6000 + 50 * i), "RHR": daily(60, lambda i: 60 + i % 5)})
    tools_seen: dict[str, set[str]] = {}
    tool_results: dict[str, str] = {}
    planner_input: list[str] = []

    def call(name: str, args: dict) -> LlmResponse:
        return LlmResponse(message={"role": "assistant", "content": [
            {"type": "tool-call", "id": "c1", "name": name, "arguments": json.dumps(args)}]})

    async def complete(self, req: LlmRequest):
        system, last = req.messages[0]["content"], req.messages[-1]
        role = role_of(system)
        if role == "planner":
            planner_input.append(json.dumps(req.messages[-1]["content"]))
            return text(json.dumps(plan))
        if role in ("writer", "answer"):
            return text("Measured 8420.")
        node = "steps" if "You are activity_agent" in system else "link"
        tools_seen[node] = {t["name"] for t in req.tools or []}
        if last["role"] == "user":
            # activity_agent reaches outside its domain; code_agent draws a chart
            return call("get_window", {"metric": "rhr"}) if node == "steps" else \
                call("make_chart", {"metrics": ["steps"], "name": "steps"})
        tool_results[node] = json.dumps(last["content"])
        return text(node_reply(8420, "steps"))

    async def classify(task, key, **kw):
        return RouteDecision(tier="hard", jev_tier="hard", probabilities={"hard": 1.0})

    monkeypatch.setattr(runner, "classify_task", classify)
    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    monkeypatch.setattr(hpipe, "jev_decide", fake_jev())
    result = await runner.run_task(wearable, provider=openrouter("k"), jev_api_key="k", workspace=tmp_path)

    assert result.state.ok, result.error
    assert tools_seen["steps"] == set(ha.AGENTS["activity_agent"].tools)         # its own tool set
    assert tools_seen["link"] == set(ha.AGENTS["code_agent"].tools)
    assert result.state.nodes["steps"].tools == ["get_window"]                   # the state records the calls
    assert result.state.nodes["link"].tools == ["make_chart"]
    assert "outside this agent's permitted metrics" in tool_results["steps"]     # domain = permission
    assert (tmp_path / "work" / "link" / "steps.svg").is_file()                  # wrote inside its own sandbox
    assert "Steps=" not in planner_input[0] and "Daily records from" in planner_input[0]   # raw lines stay behind tools


async def test_state_records_plan_nodes_judges_and_budget(tmp_path, monkeypatch):
    res, _, _ = await run({
        "planner": [json.dumps(PLAN)],
        "node": [node_reply(8420, "steps"), node_reply(61.4), node_reply(-0.32, "")],
        "dashboard": [dashboard_reply("steps.report", "heart.report")],
        "writer": ["You averaged 8420 steps a day; resting HR averaged 61.4 bpm (correlation -0.32)."],
    }, tmp_path, monkeypatch)
    assert res.ok
    # plan: who does what after what; history of attempts
    assert res.plan.nodes[2] == {"id": "link", "agent": "code_agent", "depends_on": ["steps", "heart"],
                                 "question": "Do link."}
    assert [h["attempt"] for h in res.plan.history] == [1]
    # nodes: what each was asked, what it concluded, status, attempts and timing
    assert {n.id: n.status for n in res.nodes.values()} == {"steps": "done", "heart": "done", "link": "done", "board": "done"}
    assert all(n.attempts == 1 and n.seconds is not None and n.seconds >= 0 for n in res.nodes.values())
    assert res.nodes["heart"].question == "Do heart." and "61.4 bpm" in res.nodes["heart"].conclusion
    assert res.nodes["board"].dashboard == res.dashboard
    # output reviews, no warnings, budget
    assert len(res.judges) == 1 and res.judges[0]["problems"] == [] and res.warnings == []
    assert res.budget.llm_calls == 6 and res.budget.cost > 0      # fake Jev reports a cost


async def test_state_marks_unfinished_nodes_failed_when_the_run_fails(tmp_path, monkeypatch):
    res, _, _ = await run({
        "planner": [json.dumps(PLAN)],
        "node": [node_reply(61.4)] * 6,
        "dashboard": [dashboard_reply("steps.report")] * 2,
        "writer": ["x"],
    }, tmp_path, monkeypatch, config=RunConfig(max_llm_calls=2, max_parallel=1))
    assert not res.ok and "budget" in res.failure
    statuses = {n.id: n.status for n in res.nodes.values()}
    assert statuses["steps"] == "done"                        # finished before the budget ran out
    assert all(s == "failed" for k, s in statuses.items() if k != "steps")   # nothing left pending/running


def test_specialist_task_on_an_unrecorded_metric_is_a_plan_problem():
    nodes = parse_plan(json.dumps({"tasks": [
        task("s", "cardio_agent", [], ["avg_stress_level trajectory over the window"]),
        task("c", "correlation_agent", [], ["avg_stress_level estimated with proxy_trajectory"])]}), ha.AGENTS)
    problems = agent_problems(nodes, frozenset({"avg_stress_level"}))
    assert len(problems) == 1 and "'s'" in problems[0] and "cardio_agent cannot measure" in problems[0]


def test_labelled_text_plan_becomes_the_same_task_dag():
    text = """Plan:
TASK: cardio levels
AGENT: cardio_agent
TITLE: Resting heart rate and "VO2max"
DEPENDS ON: none (no parent)
INSTRUCTIONS: Over the last 28 days, compute mean rhr ("RHR"),
  then compare it with the user's own history.
MUST REPORT:
- mean resting heart rate (bpm)
- VO2max level, as a label

TASK: metabolic
AGENT: clinical_agent
DEPENDS ON: none
INSTRUCTIONS: Flag the blood markers.
MUST REPORT: metabolic phenotype

TASK: link
AGENT: code_agent
DEPENDS ON: cardio levels, metabolic
INSTRUCTIONS: Relate the two.
MUST REPORT:
1. how fitness relates to the metabolic phenotype

TASK: lit
AGENT: evidence_agent
DEPENDS ON: none
INSTRUCTIONS: Search the literature.
SIGNALS: resting heart rate; cardiorespiratory fitness
OUTCOME: type 2 diabetes
MUST REPORT:
- verified evidence summary
"""
    nodes = parse_plan(text, ha.AGENTS)
    assert [n.id for n in nodes] == ["cardio_levels", "metabolic", "link", "lit"]
    cardio, metabolic, link, lit = nodes
    assert cardio.depends_on == () and metabolic.depends_on == () and link.depends_on == ("cardio_levels", "metabolic")
    assert cardio.title == 'Resting heart rate and "VO2max"'                       # quotes need no escaping
    assert cardio.instructions.endswith("compare it with the user's own history.")  # continued line joined
    assert cardio.must_report == ("mean resting heart rate (bpm)", "VO2max level, as a label")
    assert metabolic.must_report == ("metabolic phenotype",) and link.must_report == ("how fitness relates to the metabolic phenotype",)
    assert lit.evidence_query == {"signals": ["resting heart rate", "cardiorespiratory fitness"],
                                  "outcome": "type 2 diabetes", "population": "adults"}
    with pytest.raises(PlanError, match="instructions are empty"):
        parse_plan("TASK: a\nAGENT: cardio_agent\nMUST REPORT:\n- x", ha.AGENTS)
    with pytest.raises(PlanError, match="unknown tasks"):
        parse_plan("TASK: a\nAGENT: cardio_agent\nDEPENDS ON: ghost\nINSTRUCTIONS: x\nMUST REPORT:\n- y", ha.AGENTS)


def test_question_tasks_and_worker_conclusions():
    nodes = parse_plan("TASK: fit\nAGENT: cardio_agent\nDEPENDS ON: none\n"
                       "QUESTION: Is this user's wearable fitness low, middle or good?\n"
                       "CONCLUDE AS: one label low / middle / good, with the figures it rests on", ha.AGENTS)
    assert nodes[0].question.startswith("Is this user") and nodes[0].instructions == nodes[0].question
    assert nodes[0].must_report and "conclude as: one label" in nodes[0].must_report[0]
    r = ha.parse_worker_reply("Called fitness_profile.\nCONCLUSION: low fitness\nEVIDENCE: rhr 74 bpm (top third)\n"
                              "- steps 4200 a day (bottom third)\nMissing: none - all delivered")
    assert r["status"] == "complete" and r["conclusion"] == "low fitness" and "4200" in r["evidence"]
    assert ha.parse_worker_reply("x\nMissing: No HRV records")["missing"] == ["No HRV records"]


def test_hard_workers_get_more_tool_room_and_a_prompt_that_keeps_them_focused():
    """Hard tasks combine several measurements, so a worker may need more calls than a medium answer; the
    prompt makes the larger budget a ceiling, not a target."""
    hard, medium = ha.LEVEL_LOOP_BUDGETS["hard"], ha.LEVEL_LOOP_BUDGETS["medium"]
    assert hard.max_tool_calls >= 10 and hard.max_steps >= 8
    assert hard.max_tool_calls > medium.max_tool_calls
    prompt = hp.LEVELS["hard"]
    assert "When to stop" in prompt and "ceiling, not a target" in prompt


def test_plan_rejects_a_task_asking_an_agent_for_metrics_outside_its_scope():
    from dsh_py.orchestration.planned import agent_problems
    nodes = parse_plan(json.dumps({"tasks": [
        {**task("stress", "activity_agent"), "instructions": "Describe the avg_stress_level trajectory."},
        {**task("steps", "activity_agent"), "instructions": "Describe daily steps over the window."},
    ]}), ha.AGENTS)
    problems = agent_problems(nodes)
    assert any("stress" in p and "activity_agent" in p and "avg_stress_level" in p for p in problems)
    assert not any("'steps'" in p for p in problems)


def test_planner_reasons_silently_and_replies_with_the_plan_format_only():
    """A planner that writes its reasoning out spends its output budget before the first task."""
    prompt = hp.PLANNER.template
    assert "silently" in prompt and "before writing the plan" not in prompt
    assert "Your reply starts with the first TASK: line" in prompt
