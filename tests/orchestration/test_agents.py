"""Selectable health agents: catalog and findings validation.
(The planner that picks them is tested in tests/orchestration/test_planned.py.)"""

import json

import pytest

from dsh_py.orchestration import agents as ha
from dsh_py.prompts import DECIDE, LEVELS, MULTIPLE_CHOICE, ROLE, SPECIALIST_METHOD
from dsh_py.orchestration.dag import DEFAULT_CONCLUSION


def fact(identifier: str, value: float, unit: str) -> dict:
    """A fact-table entry as parse_findings_reply produces it."""
    return {"id": identifier, "statement": f"Measured {identifier}", "result": f"{value} {unit}",
            "value": value, "unit": unit, "scope": "2026-10-07"}


def reply(findings: list, missing: list, **extra) -> str:
    return "done\n```json\n" + json.dumps({"findings": findings, "missing": missing, **extra}) + "\n```"


def test_catalog_lists_every_planned_agent_and_prompts_exist():
    text = ha.catalog_text()
    for name in ha.AGENTS:   # the planner plans answers, not reports; the general agent is never planned
        assert (f"- {name}:" in text) == (name != ha.GENERAL)
    assert "Tools:" not in text and "Metrics:" not in text           # capability prose only
    assert "rhr" not in text and "steps" not in text                 # no metric identifiers bias routing
    for name, spec in ha.AGENTS.items():
        assert ha.agent_prompt(name).startswith(f"You are {name}.") if spec.prompt_file else ha.agent_prompt(name) == ROLE


def test_agents_do_not_receive_benchmark_calibrated_or_answer_matching_tools():
    exposed = {tool for spec in ha.AGENTS.values() for tool in spec.tools} | set(ha.WRITER_TOOLS)
    assert exposed.isdisjoint(ha.EXCLUDED_BENCHMARK_TOOLS)
    assert set(ha.RAW_RELATIONSHIP_TOOLS) <= set(ha.AGENTS["correlation_agent"].tools)
    assert set(ha.RAW_RELATIONSHIP_TOOLS) <= set(ha.AGENTS[ha.GENERAL].tools)
    assert "run_python" in ha.AGENTS[ha.GENERAL].tools
    assert ha.WRITER_TOOLS == ()


def test_prompts_require_numeric_reasoning_instead_of_calibrated_labels():
    node_prompt = (ha._PROMPTS.parent / "hard" / "node.md").read_text(encoding="utf-8")
    combined = "\n".join([MULTIPLE_CHOICE, SPECIALIST_METHOD, DEFAULT_CONCLUSION,
                            node_prompt, *LEVELS.values()]).lower()
    assert "match_label_to_option" not in combined
    assert "option_screen" not in combined
    assert "answer with its label" not in combined
    assert "label from the given list" not in combined
    assert "tool's label" not in combined
    assert "judgement your tools return" not in combined
    assert "interpret the numeric" in combined
    assert not DECIDE.rstrip().endswith("thử")


def test_each_effort_level_requests_independent_tools_in_one_batch():
    for prompt in LEVELS.values():
        lowered = prompt.lower()
        assert "independent" in lowered
        assert "together" in lowered


def test_planner_tasks_name_required_signals_without_prescribing_analysis_rules():
    planner_prompt = (ha._PROMPTS.parent / "hard" / "planner.md").read_text(encoding="utf-8").lower()

    assert "name the requested signals and scope" in planner_prompt
    assert "name no metrics" not in planner_prompt
    assert "do not prescribe tool names" in planner_prompt


def test_worker_reply_status_is_derived_from_its_missing_lines():
    done = ha.parse_worker_reply("Mean daily steps over the last 28 days: 8000 steps.")
    assert done["status"] == "complete" and done["missing"] == [] and done["artifacts"] == []
    partial = ha.parse_worker_reply("Mean daily steps: 8000.\nMissing: HRV trend - not recorded\nMissing: none")
    assert partial["status"] == "partial" and partial["missing"] == ["HRV trend - not recorded"]
    assert partial["report"] == "Mean daily steps: 8000."
    assert ha.parse_worker_reply("- Missing: steps - no records")["status"] == "unavailable"
    assert ha.parse_worker_reply("Chart drawn.\nArtifact: work/n/steps.png")["artifacts"] == ["work/n/steps.png"]
    assert ha.parse_worker_reply("Analysis complete.\nArtifact: none")["artifacts"] == []
    assert ha.parse_worker_reply("Analysis complete.\nArtifacts: N/A")["artifacts"] == []
    with pytest.raises(ValueError, match="empty reply"):
        ha.parse_worker_reply("  \n ")


def test_tool_facts_come_from_the_tool_results_not_the_model():
    from dsh_py.engine.session.log import SessionLog
    log = SessionLog()
    log.append("tool/call", {"turn": 0, "step": 0, "call_id": "a", "name": "cohort_position", "arguments": '{"metric": "rhr"}'})
    log.append("tool/result", {"turn": 0, "step": 0, "message": {"role": "tool", "tool_call_id": "a", "is_error": False,
               "content": json.dumps({"metric": "rhr", "value": 68.65, "unit": "bpm", "tertile": "highest third"})}})
    log.append("tool/call", {"turn": 0, "step": 1, "call_id": "b", "name": "summarize", "arguments": "{}"})
    log.append("tool/result", {"turn": 0, "step": 1, "message": {"role": "tool", "tool_call_id": "b", "is_error": True,
               "content": "metric not found"}})
    facts, text = ha.tool_facts(log.events)
    assert len(facts) == 1 and facts[0]["id"] == "t1" and facts[0]["statement"].startswith("cohort_position")
    assert facts[0]["value"] == 68.65 and facts[0]["unit"] == "bpm" and "highest third" in text
    assert "metric not found" not in text                                 # failed calls are no source


def test_analysis_workers_can_compute_and_segment_without_calibrated_tools():
    for name in (*ha.SPECIALISTS, "clinical_agent", "correlation_agent", ha.GENERAL):
        assert "run_python" in ha.AGENTS[name].tools, name
    for name in (*ha.SPECIALISTS, ha.GENERAL):
        assert "change_point" in ha.AGENTS[name].tools, name


def test_every_role_shares_general_analysis_principles_without_naming_tools_or_question_types():
    from dsh_py.prompts import ANALYSIS
    from dsh_py.wearable.tools import WEARABLE_TOOLS
    for name in ha.AGENTS:
        assert ANALYSIS in ha.system_prompt("easy", ha.agent_prompt(name)).render()
    text = ANALYSIS.lower()
    assert not [t for t in WEARABLE_TOOLS if t in text]                 # the tools describe themselves
    for phrase in ("recovery", "excursion", "phenotype", "diagnosis", "concordance", "option"):
        assert phrase not in text                                       # no benchmark question types
    for principle in ("by eye", "definition", "robust", "reference", "every relevant", "smallest", "contradict"):
        assert principle in text


def test_easy_answers_may_read_then_compute_then_check_and_hard_runs_have_room_to_think():
    from dsh_py.orchestration.planned import RunConfig
    assert ha.LEVEL_LOOP_BUDGETS["easy"].max_tool_calls >= 3
    assert RunConfig().max_seconds >= 1800



def test_no_tool_repeats_what_the_input_already_shows_or_another_tool_returns():
    """Profile, cohort percentiles and metric ids are in every agent's input; history baselines come from
    get_history. Duplicates cost schema tokens on every call and split the model's choice."""
    from dsh_py.wearable.tools import WEARABLE_TOOLS
    gone = {"get_profile", "get_cohort_reference", "resolve_metric", "get_baselines"}
    assert gone.isdisjoint(WEARABLE_TOOLS)
    assert gone.isdisjoint(tool for spec in ha.AGENTS.values() for tool in spec.tools)
    assert "get_history" in ha.AGENTS["activity_agent"].tools
