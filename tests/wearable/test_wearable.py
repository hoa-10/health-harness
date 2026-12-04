"""Wearable data layer and tools (groups A-F) on synthetic WearableQA-style input,
plus how the runner uses them (compact model input, routing text, tier tools, choice)."""

from __future__ import annotations

import asyncio
import inspect
import json

import pytest

import dsh_py.runner as runner
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.llm import DeepSeekAdapter
from dsh_py.wearable import (
    WEARABLE_TOOLS, compact_input, create_wearable_tools, parse_wearable_input, resolve_metric,
)
from dsh_py.wearable import analysis as an
from tests.fixtures import TEST_MODELS, fake_provider, END, daily, make_input


def bundle(series, **kw):
    return parse_wearable_input(make_input(series, **kw))


async def execute_definition(tool, arguments):
    """Exercise a ToolDefinition according to its declared execution kind.

    Most production calls go through ToolRegistry; this small helper keeps the
    focused wearable tests able to assert the underlying calculation/error.
    """
    if tool.execution_kind == "thread":
        value = await asyncio.to_thread(tool.execute, arguments, None)
    else:
        value = tool.execute(arguments, None)
    return await value if inspect.isawaitable(value) else value


def test_resolve_metric_maps_display_canonical_and_synonyms():
    assert resolve_metric("Active Cal") == resolve_metric("active_burn") == resolve_metric("active calories") == "active_burn"
    assert resolve_metric("Sleep(h)") == "sleep_duration" and resolve_metric("stress") == "avg_stress_level"
    with pytest.raises(ValueError, match="unknown metric"):
        resolve_metric("blood pressure")


def test_parser_reads_every_section_and_splits_window_from_history():
    b = bundle({"RHR": daily(60, lambda i: 60.0), "Active Cal": daily(40, lambda i: 300.0)})
    assert b.end == END and len(b.window("rhr")) == 28 and len(b.history_values("rhr")) == 32
    assert b.profile["age"] == 45 and b.blood["glu"] == 92.0 and b.cohort["steps"]["p50"] == 8100.0
    assert set(b.options) == {"A", "B", "C"} and "resting heart rate" in b.question
    assert parse_wearable_input("How many steps did I take today?") is None


def test_compact_input_hides_the_raw_lines():
    text = make_input({"RHR": daily(60, lambda i: 60.0 + i)})
    b = parse_wearable_input(text)
    compact = compact_input(text, b)
    assert "RHR=" not in compact and "Daily records from" in compact and "=== QUESTION ===" in compact
    assert "BLOOD BIOMARKER PANEL" in compact


def test_raw_relationship_tools_return_numbers_without_calibrated_judgements():
    a = [float((i * 7) % 11) for i in range(28)]
    b = bundle({
        "RHR": daily(28, lambda i: a[i]),
        "Stress": daily(28, lambda i: 2 * a[i] + 1),
        "Steps": daily(28, lambda i: 1000.0 + i),
    })
    table = an.correlation_table(b, "rhr", "avg_stress_level", max_lag=2)
    pairs = an.pairwise_correlations(b, ["rhr", "avg_stress_level", "steps"])
    assert table["by_lag"][0]["r"] == 1.0
    assert {"label", "strength", "best_lag", "best_r"}.isdisjoint(table)
    assert len(pairs["pairs"]) == 3
    assert all(set(row) == {"pair", "r", "n"} for row in pairs["pairs"])


def test_read_only_wearable_tools_use_bounded_thread_execution():
    """The calculations exposed to subagents are synchronous and must be
    explicitly dispatched off the event loop with an individual timeout."""
    b = bundle({"RHR": daily(28, lambda i: float(i)), "Steps": daily(28, lambda i: 8000.0 + i)})
    tools = {t.name: t for t in create_wearable_tools(
        b, ["query_metric", "trajectory_profile", "correlation_table"]
    )}
    assert set(tools) == {"query_metric", "trajectory_profile", "correlation_table"}
    assert all(t.execution_kind == "thread" for t in tools.values())
    assert all(t.is_concurrency_safe is True for t in tools.values())
    assert all(t.timeout_seconds == 10 for t in tools.values())


def test_model_facing_tool_schemas_do_not_contain_empty_enum_values():
    """Gemini rejects OpenAPI enums containing an empty string."""
    b = bundle({"RHR": daily(28, lambda i: float(i))})
    schema = next(t for t in create_wearable_tools(b, ["query_metric"])
                  if t.name == "query_metric").to_schema().parameters

    def enums(value):
        if isinstance(value, dict):
            if "enum" in value:
                yield value["enum"]
            for child in value.values():
                yield from enums(child)
        elif isinstance(value, list):
            for child in value:
                yield from enums(child)

    assert all("" not in enum for enum in enums(schema))


def test_exposed_tool_descriptions_add_one_compact_usage_hint():
    """Every tool shown to a subagent says when to choose it without bloating context."""
    b = bundle({"RHR": daily(28, lambda i: float(i))})
    from dsh_py.orchestration.agents import AGENTS
    from dsh_py.orchestration.lead import LEAD_TOOLS
    exposed = sorted({name for spec in AGENTS.values() for name in spec.tools} | set(LEAD_TOOLS))
    tools = create_wearable_tools(b, exposed)

    assert all(tool.description.count("Use when ") == 1 for tool in tools)
    assert all(len(tool.description.split()) <= 60 for tool in tools)


async def test_raw_relationship_tools_are_exposed_by_the_registry():
    b = bundle({"RHR": daily(28, lambda i: float(i)), "Stress": daily(28, lambda i: float(i * 2))})
    tools = {t.name: t for t in create_wearable_tools(
        b, ["correlation_table", "pairwise_correlations"]
    )}
    result = json.loads(await execute_definition(tools["correlation_table"],
        tools["correlation_table"].parameters(
            metric_a="rhr", metric_b="avg_stress_level", max_lag=0
        )
    ))
    assert result["by_lag"]["0"]["r"] == 1.0


async def test_tools_refuse_metrics_outside_the_permitted_domain():
    b = bundle({"RHR": daily(28, lambda i: 60.0), "Steps": daily(28, lambda i: 8000.0)})
    tools = {t.name: t for t in create_wearable_tools(b, ["trajectory_profile", "cohort_position"], metrics=("steps",))}
    ok = json.loads(await execute_definition(
        tools["trajectory_profile"], tools["trajectory_profile"].parameters(metric="Steps")
    ))
    assert ok["metric"] == "steps"
    with pytest.raises(ValueError, match="outside this agent's permitted metrics"):
        await execute_definition(tools["trajectory_profile"], tools["trajectory_profile"].parameters(metric="rhr"))
    with pytest.raises(ValueError, match="unknown wearable tools"):
        create_wearable_tools(b, ["teleport"])
    assert len(WEARABLE_TOOLS) == len(set(WEARABLE_TOOLS))


async def test_runner_lead_sees_compact_data_and_extracts_choice(tmp_path, monkeypatch):
    from dsh_py.orchestration.agents import AGENTS
    from dsh_py.orchestration.lead import LEAD_TOOLS
    text = make_input({"RHR": daily(60, lambda i: 60.0 + (i % 3))})
    seen: dict = {}

    async def complete(self, req):
        system = req.messages[0]["content"]
        if "You are the lead agent" in system:
            seen["lead_tools"] = [t["name"] for t in req.tools or []]
            seen["lead_user"] = json.dumps(req.messages[1]["content"])
            if not any(m.get("role") == "tool" for m in req.messages):
                return LlmResponse(message={"role": "assistant", "content": [{
                    "type": "tool-call", "id": "d1", "name": "delegate", "arguments": json.dumps({"tasks": [{
                        "id": "heart", "agent": "cardio_agent", "purpose": "It answers the request.",
                        "question": "Measure mean resting heart rate over the window."}]})}]})
            reply = "Mean RHR is 61.\nAnswer: A"
        elif "You review a proposed answer" in system:
            reply = '{"status": "pass", "issues": []}'
        else:
            seen["tools"] = [t["name"] for t in req.tools or []]
            seen["user"] = json.dumps(req.messages[-1]["content"])
            reply = "CONCLUSION: mean RHR 61 bpm\nEVIDENCE: summarize rhr mean 61 bpm"
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": reply}]})

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task(text, provider=fake_provider(), workspace=tmp_path,
                                   config=runner.RunConfig(output_policy=False))
    assert seen["lead_tools"] == [*LEAD_TOOLS, "delegate"]          # the lead works with tools and delegates
    for user in (seen["lead_user"], seen["user"]):                  # both see the data description, not raw days
        assert "RHR=" not in user and "Daily records from" in user
    assert "=== OPTIONS" in seen["user"]                            # workers see the answer options too
    assert seen["tools"] == list(AGENTS["cardio_agent"].tools)
    assert result.state.choice == "A" and result.state.input.data.end == END


def test_tool_schemas_leave_the_metric_catalog_to_the_input_and_drop_generated_titles():
    """Tool schemas are resent with every model call: the metric ids are stated once, in the data profile every
    agent receives, and pydantic's per-property titles only repeat the property names."""
    from dsh_py.wearable import ALL_METRICS, WEARABLE_TOOLS, create_wearable_tools
    bundle = parse_wearable_input(make_input({"Steps": daily(28, lambda i: 6000.0)}))
    schemas = [d.to_schema() for d in create_wearable_tools(bundle, list(WEARABLE_TOOLS), ALL_METRICS)]
    text = json.dumps([s.parameters for s in schemas])
    assert '"title"' not in text
    assert "vo2max" not in text and "avg_stress_level" not in text
    assert "data profile" in json.dumps(next(s.parameters for s in schemas if s.name == "trajectory_profile"))


def test_relationships_can_be_measured_over_the_history_and_across_lags():
    """A metric missing from the window still has a history: its co-movement with the recorded metrics is
    measured there. Every pair is reported at every lag, as numbers only."""
    days = 120
    b = bundle({"RHR": daily(days, lambda i: 60 + i % 7 if i < days - 28 else None),
                "Steps": daily(days, lambda i: 9000 - 100 * (i % 7)),
                "HRV": daily(days, lambda i: 50 + (i * 3) % 11)})
    window = an.correlation_table(b, "rhr", "steps", 1)
    history = an.correlation_table(b, "rhr", "steps", 1, period="history")
    assert window["by_lag"][0]["n"] == 0 and history["by_lag"][0]["n"] >= 60
    assert history["by_lag"][0]["r"] == -1.0 and history["period"] == "history"
    table = an.pairwise_correlations(b, ["rhr", "steps", "hrv"], period="history", max_lag=2)
    rhr_steps = next(p for p in table["pairs"] if p["pair"] == ["rhr", "steps"])
    assert set(rhr_steps["by_lag"]) == {-2, -1, 0, 1, 2} and rhr_steps["r"] == -1.0
    assert "label" not in json.dumps(table) and "rank" not in table


def test_data_profile_names_no_tool():
    """The data profile describes the data; which tool an agent uses is its own choice from its own tools."""
    from dsh_py.wearable import describe_data
    from dsh_py.wearable.tools import WEARABLE_TOOLS
    b = bundle({"Steps": daily(60, lambda i: 6000.0), "RHR": daily(60, lambda i: 60.0 if i < 30 else None)},
               question="How did the user's stress level and resting heart rate change?")
    text = describe_data(b)
    assert "history only" in text or "NOT recorded" in text
    assert not [t for t in WEARABLE_TOOLS if t in text]


def test_position_tool_returns_numbers_without_a_threshold_label():
    from dsh_py.wearable import create_wearable_tools
    b = parse_wearable_input(make_input({"Steps": daily(60, lambda i: 9000 if i < 32 else 5000)}))
    b.cohort["steps"] = {"_min": 1000, "p10": 4000, "p25": 6000, "p50": 8000, "p75": 10000, "p90": 12000, "_max": 20000}
    tools = {d.name: d for d in create_wearable_tools(b, ["cohort_position"], ("steps",),
                                                      fs=None, shell=None, work_dir=None)}
    pos = json.loads(tools["cohort_position"].execute(tools["cohort_position"].parameters(metric="steps"), None))
    assert "percentile" in pos and not {"tertile", "near_boundary"} & set(pos)
    for d in tools.values():
        assert "label" not in d.description and "tertile" not in d.description


def test_deviation_runs_reports_days_and_runs_outside_a_band_the_agent_defines():
    # first half steady at 100 (+-1), second half: a 3-day run at 130, back inside after it, one low day
    vals = [100 + (i % 3 - 1) for i in range(14)] + [100, 130, 131, 130, 100, 101, 99, 100, 70, 100, 99, 101, 100, 100]
    b = parse_wearable_input(make_input({"RHR": daily(28, lambda i: vals[i])}))
    res = an.deviation_runs(b, "rhr", reference="first_half", center="median", spread="nmad", k=3,
                            evaluate="second_half")
    assert res["reference"]["center"] == 100 and res["bounds"][0] < 100 < res["bounds"][1]
    assert res["n_outside"] == 4 and res["n_above"] == 3 and res["n_below"] == 1
    big = max(res["runs"], key=lambda r: r["days"])
    assert big["days"] == 3 and big["direction"] == "above" and big["peak_value"] == 131
    window = b.window("rhr")
    assert big["start"] == str(window[15][0]) and big["back_inside_on"] == str(window[18][0])
    assert big["days_peak_to_back"] == 2                          # peak on day 16, back inside on day 18
    assert big["settled_on"] == str(window[18][0]) and big["days_peak_to_settled"] == 2
    assert "label" not in json.dumps(res) and "description" not in res
    # grazing the band edge is back inside, but never two days near the center: not settled
    graze = vals[:15] + [130, 131, 103, 130, 103, 130, 103, 130, 103, 130, 103, 130, 103]
    g = an.deviation_runs(parse_wearable_input(make_input({"RHR": daily(28, lambda i: graze[i])})), "rhr",
                          reference="first_half", center="median", spread="nmad", k=3, evaluate="second_half")
    assert g["runs"][0]["back_inside_on"] is not None and g["runs"][0]["settled_on"] is None


def test_trajectory_profile_gives_numbers_not_a_shape_name():
    hump = parse_wearable_input(make_input({"RHR": daily(28, lambda i: 60 + 10 - abs(i - 14) * 0.7)}))
    res = an.trajectory_profile(hump, "rhr")
    assert len(res["weekly_means"]) == 4 and res["quadratic"]["r2"] > res["linear"]["r2"]
    assert res["quadratic"]["vertex_inside_window"] and abs(res["max"]["day_index"] - 14) <= 1
    assert "label" not in json.dumps(res)


def test_compare_periods_tool_gives_cohens_d_without_a_size_label():
    from dsh_py.wearable import create_wearable_tools
    b = parse_wearable_input(make_input({"RHR": daily(28, lambda i: 60 + (i >= 14) * 5 + i % 2)}))
    tool = create_wearable_tools(b, ["compare_periods"], fs=None, shell=None, work_dir=None)[0]
    res = json.loads(tool.execute(tool.parameters(metric="rhr", period_a="second_half", period_b="first_half"), None))
    assert "cohens_d" in res and "effect_size" not in res


def test_pairwise_correlations_summarises_groups_without_ranking_them():
    b = parse_wearable_input(make_input({"RHR": daily(28, lambda i: 60 + i), "Stress": daily(28, lambda i: 20 + i),
                                         "Steps": daily(28, lambda i: 9000 - 50 * i), "HRV": daily(28, lambda i: (i * 7) % 11)}))
    res = an.pairwise_correlations(b, [], groups=[["rhr", "avg_stress_level", "steps"], ["rhr", "hrv", "steps"]])
    first, second = res["groups"]
    assert len(first["pairs"]) == 3 and first["mean_abs_r"] == 1.0 and first["min_abs_r"] == 1.0
    assert second["min_abs_r"] < 1.0 and "rank" not in json.dumps(res).replace("no ranking", "")


def test_blood_derived_computes_indices_without_flags():
    b = parse_wearable_input(make_input({"RHR": daily(5, lambda i: 60.0)}))
    b.blood.update({"glu": 100.0, "ins": 20.25, "tg": 150.0, "hdl": 50.0, "chol": 200.0})
    res = an.blood_derived(b)
    assert res["derived"] == {"homa_ir": 5.0, "tg_hdl_ratio": 3.0, "non_hdl": 150.0}
    assert "flag" not in json.dumps(res) and "resistant" not in json.dumps(res)
    b.blood.pop("ins")
    assert an.blood_derived(b)["not_computable"] == {"homa_ir": ["ins"]}


def test_cohort_position_takes_several_metrics_in_one_call():
    from dsh_py.wearable import create_wearable_tools
    b = parse_wearable_input(make_input({"Steps": daily(28, lambda i: 8000.0), "RHR": daily(28, lambda i: 60.0)}))
    b.cohort["steps"] = {"_min": 1000, "p10": 4000, "p25": 6000, "p50": 8000, "p75": 10000, "p90": 12000, "_max": 20000}
    b.cohort["rhr"] = {"_min": 40, "p10": 49, "p25": 54, "p50": 60, "p75": 66, "p90": 71, "_max": 93}
    tool = create_wearable_tools(b, ["cohort_position"], fs=None, shell=None, work_dir=None)[0]
    res = json.loads(tool.execute(tool.parameters(metrics=["steps", "rhr"]), None))
    assert [p["metric"] for p in res["positions"]] == ["steps", "rhr"] and all(p["percentile"] == 50 for p in res["positions"])


async def test_json_data_gives_the_same_bundle_and_input_as_the_pasted_text(tmp_path, monkeypatch):
    from dsh_py.wearable.data import bundle_from_json, bundle_to_json, compact_input, describe_data, render_input
    text = make_input({"Steps": daily(40, lambda i: 6000.0 + i), "RHR": daily(40, lambda i: 60.0)})
    pasted = parse_wearable_input(text)
    start, end = text.index("=== USER PROFILE"), text.index("=== QUESTION")
    question = text[:start] + text[end:]
    data = json.dumps(bundle_to_json(pasted))
    b = bundle_from_json(data, question)
    assert (b.values, b.blood, b.cohort, b.question, b.options) == (pasted.values, pasted.blood, pasted.cohort,
                                                                  pasted.question, pasted.options)
    shown = render_input(question, b)
    assert "Steps=" not in shown and "Data profile" in shown and shown.index("=== SENSOR DATA") < shown.index("=== QUESTION")
    assert describe_data(b) in compact_input(text, pasted)
