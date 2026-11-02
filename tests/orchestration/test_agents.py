"""Selectable health agents: catalog and findings validation.
(The planner that picks them is tested in tests/orchestration/test_planned.py.)"""

import json

import pytest

from dsh_py.orchestration import agents as ha
from dsh_py.prompts import DECIDE, MULTIPLE_CHOICE
from dsh_py.orchestration.dag import DEFAULT_CONCLUSION


def fact(identifier: str, value: float, unit: str) -> dict:
    """A fact-table entry as parse_findings_reply produces it."""
    return {"id": identifier, "statement": f"Measured {identifier}", "result": f"{value} {unit}",
            "value": value, "unit": unit, "scope": "2026-10-07"}


def reply(findings: list, missing: list, **extra) -> str:
    return "done\n```json\n" + json.dumps({"findings": findings, "missing": missing, **extra}) + "\n```"


def test_catalog_lists_every_planned_agent_and_prompts_exist():
    text = ha.catalog_text()
    for name in ha.AGENTS:   # the lead may plan every agent
        assert f"- {name}:" in text
    assert "Tools:" not in text and "Metrics:" not in text           # capability prose only
    assert "rhr" not in text and "steps" not in text                 # no metric identifiers bias routing



def worker_registry(name):
    from dsh_py.engine.tools import ToolRegistry
    from dsh_py.wearable import create_wearable_tools
    from dsh_py.wearable.data import WearableBundle
    spec, registry = ha.AGENTS[name], ToolRegistry()
    for d in create_wearable_tools(WearableBundle(), list(spec.tools), spec.metrics, fs=None, shell=None, work_dir=None):
        registry.register(d)
    return registry


def test_worker_prompt_states_role_domain_tools_and_contract_without_contradictions():
    for name, spec in ha.AGENTS.items():
        registry = worker_registry(name)
        prompt = ha.worker_prompt(name, registry, node_id="n1")
        assert prompt.startswith(f"You are {name}, one measurement worker") and spec.role in prompt
        for t in registry.get_available_tools():                          # every tool it was given, described
            assert f"- {t.name}: {t.description}" in prompt
        assert "CONCLUSION:" in prompt and "EVIDENCE:" in prompt and "Missing:" in prompt
        assert ("work/n1/" in prompt) == ("run_python" in spec.tools or "make_chart" in spec.tools)
    for gone in ("delegated subagent", "approval", "same language", "recommend", "Medical safety"):
        assert gone not in ha.NODE.template, gone                         # engine notes and writer duties stay out
    assert "Metrics you can read: steps," in ha.worker_prompt("activity_agent", worker_registry("activity_agent"))


def test_agents_do_not_receive_benchmark_calibrated_or_answer_matching_tools():
    exposed = {tool for spec in ha.AGENTS.values() for tool in spec.tools} | set(ha.WRITER_TOOLS)
    assert exposed.isdisjoint(ha.EXCLUDED_BENCHMARK_TOOLS)
    assert set(ha.RAW_RELATIONSHIP_TOOLS) <= set(ha.AGENTS["correlation_agent"].tools)
    assert ha.WRITER_TOOLS == ()


def test_prompts_require_numeric_reasoning_instead_of_calibrated_labels():
    node_prompt = (ha._PROMPTS.parent / "hard" / "node.md").read_text(encoding="utf-8")
    combined = "\n".join([MULTIPLE_CHOICE, DEFAULT_CONCLUSION,
                            node_prompt]).lower()
    assert "match_label_to_option" not in combined
    assert "option_screen" not in combined
    assert "answer with its label" not in combined
    assert "label from the given list" not in combined
    assert "tool's label" not in combined
    assert "judgement your tools return" not in combined
    assert "the interpretation is yours" in combined
    assert not DECIDE.rstrip().endswith("thử")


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
    for name in (*ha.SPECIALISTS, "clinical_agent", "correlation_agent"):
        assert "run_python" in ha.AGENTS[name].tools, name
    for name in ha.SPECIALISTS:
        assert "change_point" in ha.AGENTS[name].tools, name


def test_every_role_shares_general_analysis_principles_without_naming_tools_or_question_types():
    from dsh_py.prompts import ANALYSIS
    from dsh_py.wearable.tools import WEARABLE_TOOLS
    assert ANALYSIS in ha.system_prompt(DECIDE).render()                  # the writer keeps them
    text = ANALYSIS.lower()
    assert not [t for t in WEARABLE_TOOLS if t in text]                 # the tools describe themselves
    for phrase in ("recovery", "excursion", "phenotype", "diagnosis", "concordance", "option"):
        assert phrase not in text                                       # no benchmark question types
    for principle in ("by eye", "definition", "robust", "reference", "every relevant", "smallest", "contradict"):
        assert principle in text


def test_workers_may_read_then_compute_then_check_and_runs_have_room_to_think():
    from dsh_py.orchestration.planned import RunConfig
    assert ha.WORKER_BUDGET.max_tool_calls >= 3
    assert RunConfig().max_seconds >= 1800



def test_no_tool_repeats_what_the_input_already_shows_or_another_tool_returns():
    """Profile, cohort percentiles and metric ids are in every agent's input; history baselines come from
    get_history. Duplicates cost schema tokens on every call and split the model's choice."""
    from dsh_py.wearable.tools import WEARABLE_TOOLS
    gone = {"get_profile", "get_cohort_reference", "resolve_metric", "get_baselines"}
    assert gone.isdisjoint(WEARABLE_TOOLS)
    assert gone.isdisjoint(tool for spec in ha.AGENTS.values() for tool in spec.tools)
    assert "query_metric" in ha.AGENTS["activity_agent"].tools and "get_history" not in ha.AGENTS["activity_agent"].tools


def test_bold_contract_labels_parse_like_plain_ones():
    r = ha.parse_worker_reply("**CONCLUSION:** RHR never departed.\n\n**EVIDENCE:** band 46-55 bpm.\n\n**Missing:** None")
    assert r["conclusion"] == "RHR never departed." and r["evidence"] == "band 46-55 bpm."
    assert r["missing"] == [] and r["status"] == "complete"
