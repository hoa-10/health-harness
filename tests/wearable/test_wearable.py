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


def test_excursion_count_counts_second_half_days_beyond_threshold():
    vals = [100.0, 102.0, 98.0, 101.0, 99.0, 100.0, 103.0, 97.0, 100.0, 101.0, 99.0, 100.0, 102.0, 98.0] + [100.0] * 11 + [150.0] * 3
    b = bundle({"Steps": daily(28, lambda i: vals[i])})
    res = an.excursion_count(b, "steps")
    assert res["excursion_days"] == 3 and res["label"] == "several (3-4)" and res["above"] == 3


def test_trend_shape_five_way():
    up = bundle({"RHR": daily(28, lambda i: 50.0 + i + (i % 3))})
    hump = bundle({"RHR": daily(28, lambda i: 60.0 + 10 - abs(i - 14))})
    flat = bundle({"RHR": daily(28, lambda i: 60.0 + (1 if i % 2 else -1))})
    assert an.trend_shape(up, "rhr")["label"] == "up"
    assert an.trend_shape(hump, "rhr")["label"] == "hump"
    assert an.trend_shape(flat, "rhr")["label"] == "flat"


def test_anomaly_episode_uses_history_median_plus_minus_two_nmad():
    def f(i):
        if i < 60:
            return 60.0 + (i % 5) - 2               # history: 58..62
        d = i - 60                                   # window day
        return 90.0 if d in (5, 6, 7, 20, 21) else 60.0
    b = bundle({"RHR": daily(88, f)})
    res = an.anomaly_episode(b, "rhr")
    assert res["sustained_episodes"] == 2 and res["label"] == "two_episodes"


def test_recovery_time_counts_days_from_peak_back_to_baseline():
    def f(i):
        base = [60.0, 61.0, 59.0, 60.0, 61.0, 59.0, 60.0]
        if i < 7:
            return base[i]
        return {10: 70.0, 11: 75.0, 12: 70.0, 13: 66.0}.get(i, 60.0)
    res = an.recovery_time(bundle({"RHR": daily(28, f)}), "rhr")
    assert res["peak_day"] == 11 and res["recovery_days"] == 3 and res["label"] == "moderate"


def test_lagged_correlation_same_day_and_lead():
    a = [float((i * 7) % 11) for i in range(28)]
    same = bundle({"RHR": daily(28, lambda i: a[i]), "Stress": daily(28, lambda i: 2 * a[i] + 1)})
    assert an.lagged_correlation(same, "rhr", "avg_stress_level")["label"] == "same day, strong, positive"
    lead = bundle({"RHR": daily(28, lambda i: a[i]), "Stress": daily(28, lambda i: a[i - 2] if i >= 2 else 5.0)})
    res = an.lagged_correlation(lead, "rhr", "avg_stress_level")
    assert res["best_lag"] == 2 and res["label"].startswith("rhr leads avg_stress_level")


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
        b, ["get_window", "summarize", "correlation_table"]
    )}
    assert set(tools) == {"get_window", "summarize", "correlation_table"}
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
    exposed = sorted({name for spec in runner.health_agents.AGENTS.values() for name in spec.tools})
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


def test_blood_panel_flags_and_homa_ir():
    b = bundle({"RHR": daily(28, lambda i: 60.0)}, blood="glu: 110.0, ins: 12.0, tg: 180.0, hdl: 35.0, hgba1c: 6.0")
    res = an.blood_panel_assess(b)
    assert res["markers"]["glu"]["flag"] == "impaired fasting glucose" and res["markers"]["hdl"]["flag"] == "low"
    assert res["derived"]["homa_ir"]["flag"] == "insulin resistant"
    assert len(res["metabolic_syndrome_lab_criteria_met"]) == 3


def test_option_screen_and_label_matching():
    b = bundle({"RHR": daily(28, lambda i: 60.0)}, options={
        "A": "steps never left its first-half typical range (no excursion days)",
        "B": "base management solely on body-mass index",
        "C": "steps departed on several days (3-4 excursion days)"})
    flags = an.option_screen(b)["options"]
    assert flags["B"]["violations"] and not flags["A"]["violations"]
    assert an.match_label_to_option(b, "several (3-4)")["ranked"][0]["option"] == "C"


async def test_tools_refuse_metrics_outside_the_permitted_domain():
    b = bundle({"RHR": daily(28, lambda i: 60.0), "Steps": daily(28, lambda i: 8000.0)})
    tools = {t.name: t for t in create_wearable_tools(b, ["get_window", "summarize"], metrics=("steps",))}
    ok = json.loads(await execute_definition(
        tools["summarize"], tools["summarize"].parameters(metric="Steps")
    ))
    assert ok["mean"] == 8000.0
    with pytest.raises(ValueError, match="outside this agent's permitted metrics"):
        await execute_definition(tools["get_window"], tools["get_window"].parameters(metric="rhr"))
    with pytest.raises(ValueError, match="unknown wearable tools"):
        create_wearable_tools(b, ["teleport"])
    assert len(WEARABLE_TOOLS) == len(set(WEARABLE_TOOLS))


async def test_runner_lead_sees_compact_data_and_extracts_choice(tmp_path, monkeypatch):
    text = make_input({"RHR": daily(60, lambda i: 60.0 + (i % 3))})
    routed: list[str] = []
    seen: dict = {}

    async def classify(task, key, **kw):
        routed.append(task)
        return RouteDecision(tier="easy", jev_tier="easy", probabilities={"easy": 1.0})

    async def complete(self, req):
        system = req.messages[0]["content"]
        if "All tasks of the plan have finished" in json.dumps(req.messages[-1]["content"], ensure_ascii=False):
            system = json.dumps(req.messages[-1]["content"], ensure_ascii=False)   # the lead's chat, now deciding
        if "You are the lead agent" in system:
            seen["lead_tools"] = req.tools
            reply = ("ASSUMPTIONS: none\nTASK: heart\nAGENT: cardio_agent\nDEPENDS ON: none\n"
                     "QUESTION: Measure mean resting heart rate over the window.\nPURPOSE: It answers the request.")
        elif "All tasks of the plan have finished" in system:
            seen["writer_system"] = system
            reply = "Mean RHR is 61.\nAnswer: A"
        else:
            seen["tools"] = [t["name"] for t in req.tools or []]
            seen["user"] = json.dumps(req.messages[-1]["content"])
            reply = "CONCLUSION: mean RHR 61 bpm\nEVIDENCE: summarize rhr mean 61 bpm"
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": reply}]})

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    result = await runner.run_task(text, provider=fake_provider(), workspace=tmp_path,
                                   config=runner.RunConfig(output_policy=False))
    assert routed == []  # no external routing call
    assert not seen["lead_tools"]                      # the lead only plans
    assert "RHR=" not in seen["user"] and "Daily records from" in seen["user"]
    assert seen["tools"] == list(runner.health_agents.AGENTS["cardio_agent"].tools)
    assert "Answer:" in seen["writer_system"]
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
    assert "data profile" in json.dumps(next(s.parameters for s in schemas if s.name == "summarize"))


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


def test_history_summary_reports_robust_statistics_not_a_percentile_usual_range():
    """A tool that calls p10-p90 the 'usual range' contradicts the robust-statistics principle every agent gets."""
    from dsh_py.wearable.tools import WEARABLE_TOOLS
    b = bundle({"RHR": daily(90, lambda i: 60.0 + i % 7)})
    out = an.history_summary(b, "rhr")
    assert "median" in out and "nmad" in out and not any("p10" in k or "usual" in k for k in out)
    schemas = {d.name: d.to_schema().description for d in create_wearable_tools(b, list(WEARABLE_TOOLS), ["rhr"])}
    assert "p10" not in schemas["get_history"]


def test_position_and_baseline_tools_return_numbers_without_a_threshold_label():
    from dsh_py.wearable import create_wearable_tools
    b = parse_wearable_input(make_input({"Steps": daily(60, lambda i: 9000 if i < 32 else 5000)}))
    b.cohort["steps"] = {"_min": 1000, "p10": 4000, "p25": 6000, "p50": 8000, "p75": 10000, "p90": 12000, "_max": 20000}
    tools = {d.name: d for d in create_wearable_tools(b, ["cohort_position", "baseline_compare"], ("steps",),
                                                      fs=None, shell=None, work_dir=None)}
    pos = json.loads(tools["cohort_position"].execute(tools["cohort_position"].parameters(metric="steps"), None))
    base = json.loads(tools["baseline_compare"].execute(tools["baseline_compare"].parameters(metric="steps"), None))
    assert "percentile" in pos and not {"tertile", "near_boundary"} & set(pos)
    assert "robust_z" in base and "pct_change" in base and "label" not in base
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
    assert "label" not in json.dumps(res) and "description" not in res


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
