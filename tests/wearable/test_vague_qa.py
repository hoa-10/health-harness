"""query_metric (explicit date ranges), the Vague-QA input builder and its scorer."""

from __future__ import annotations

from datetime import date

import pytest

from dsh_py.wearable import WearableBundle, parse_wearable_input
from dsh_py.wearable import analysis as an
from eval.vague_qa.score import best_iou, iou, op_match, score
from scripts import run_vague_qa
from scripts.run_vague_qa import BENCHMARK_PROTOCOL, OUT, task_text


def _bundle() -> WearableBundle:
    b = WearableBundle()
    b.values["steps"] = {date(2025, 3, d): float(1000 * d) for d in range(1, 32) if d != 10}   # 10/03 not recorded
    return b


def test_neutral_harmness_run_uses_an_isolated_result_file():
    assert BENCHMARK_PROTOCOL == "harness_lead_v3"
    assert OUT.name == "results.jsonl"


def test_runtime_environment_can_select_iteracompute(monkeypatch):
    monkeypatch.setenv("HARNESS_PROVIDER", "itera")
    monkeypatch.setattr(run_vague_qa, "provider_by_name", lambda name: name)

    assert run_vague_qa.configured_provider() == "itera"


def test_query_metric_aggregates_over_an_inclusive_range():
    b = _bundle()
    r = an.query_metric(b, "steps", date(2025, 3, 8), date(2025, 3, 12), "summary")
    assert r["days_in_range"] == 5 and r["days_recorded"] == 4
    assert r["result"]["max"] == {"date": "2025-03-12", "value": 12000.0}
    assert an.query_metric(b, "steps", date(2025, 3, 1), date(2025, 3, 31), "count", ">", 25000)["result"] == 6
    assert an.query_metric(b, "steps", date(2025, 3, 1), date(2025, 3, 3), "mean")["result"] == 2000.0
    weekly = an.query_metric(b, "steps", date(2025, 3, 1), date(2025, 3, 31), "mean", group_by="month")
    assert [g["period"] for g in weekly["groups"]] == ["2025-03"]
    with pytest.raises(ValueError):
        an.query_metric(b, "steps", date(2025, 3, 1), date(2025, 3, 31), "count")      # no threshold
    with pytest.raises(ValueError):
        an.query_metric(b, "steps", date(2024, 1, 1), date(2025, 3, 31), "values")    # too long to list


def test_task_text_keeps_only_records_up_to_today_and_no_gold():
    rows = [{"user_id": 1, "date": date(2025, 3, d), "steps": 1000.0 * d, "rhr": None} for d in range(1, 11)]
    item = {"id": "x", "user_id": 1, "today": "2025-03-05", "question": "Hôm qua tôi đi bao nhiêu bước?",
            "options": {"A": "4.000 bước", "B": "5.000 bước"}}
    text = task_text(item, rows)
    b = parse_wearable_input(text)
    assert max(b.values["steps"]) == date(2025, 3, 5) and "rhr" not in b.values
    assert b.question == item["question"] and b.options == item["options"]


def test_scorer_iou_and_operation_match():
    assert iou((date(2025, 3, 1), date(2025, 3, 31)), (date(2025, 3, 1), date(2025, 3, 31))) == 1.0
    assert best_iou([(date(2025, 3, 1), date(2025, 3, 15))], [["2025-03-16", "2025-03-31"]]) == 0.0
    item = {"answer": "B", "type": "count",
            "gold_query": {"metric": "steps", "op": "count", "where": "> 10000", "ranges": [["2025-03-01", "2025-03-31"]]}}
    run = {"choice": "B", "tool_calls": [{"name": "query_metric", "args": {
        "metric": "Steps", "start_date": "2025-03-01", "end_date": "2025-03-31", "operation": "count",
        "comparator": ">", "threshold": 10000}}]}
    run |= {"declared_metric": "steps", "declared_ranges": [["2025-03-01", "2025-03-31"]]}
    s = score(item, run)
    assert s["correct"] and s["metric"] and s["time_iou"] == 1.0 and s["all_correct"] and s["op_match"]
    assert s["consistent"] and s["queried_f1"] == 1.0
    run["tool_calls"][0]["args"]["threshold"] = 8000
    assert not score(item, run)["op_match"]
    assert not op_match(item, [])
    run["declared_ranges"] = [["2025-03-01", "2025-03-30"]]          # one day short: not exact, not consistent
    s = score(item, run)
    assert 0.9 < s["time_iou"] < 1 and not s["all_correct"] and not s["consistent"]
    cmp = {"answer": "A", "type": "compare", "gold_query": {"metric": "steps", "op": "compare",
           "ranges": [["2025-03-01", "2025-03-31"]], "base": [["2025-01-01", "2025-01-31"]]}}
    both = {"choice": "A", "declared_metric": "steps",
            "declared_ranges": [["2025-03-01", "2025-03-31"], ["2025-01-01", "2025-01-31"]]}
    assert score(cmp, both)["all_correct"]
    both["declared_ranges"].reverse()                                 # base first: wrong order
    assert score(cmp, both)["time_iou"] == 0.0


def test_compare_ranges_and_trend_range():
    b = _bundle()
    r = an.compare_ranges(b, "steps", (date(2025, 3, 21), date(2025, 3, 31)), (date(2025, 3, 1), date(2025, 3, 11)))
    assert r["range"]["mean"] == 26000.0 and r["base"]["days_recorded"] == 10
    assert r["mean_pct_change"] == round(100 * (26000 - r["base"]["mean"]) / r["base"]["mean"], 2)
    t = an.trend_range(b, "steps", date(2025, 3, 1), date(2025, 3, 31))
    assert t["change"]["fitted_line_pct"] > 1000 and t["change"]["first_vs_last_30_days"]["mean_pct"] > 0
    assert [m["month"] for m in t["monthly"]] == ["2025-03"]
    assert "too few" in an.trend_range(b, "steps", date(2025, 3, 1), date(2025, 3, 5))["note"]


def test_window_free_description():
    from dsh_py.wearable import describe_data
    text = describe_data(_bundle(), window=False)
    assert "Analysis window" not in text and "2025-03-01 to 2025-03-31" in text


async def test_runner_clock_follows_today_and_offers_query_metric(tmp_path, monkeypatch):
    import json
    from datetime import datetime

    import dsh_py.runner as runner
    from dsh_py.engine.agent.loop import LlmResponse
    from tests.fixtures import fake_provider
    from dsh_py.llm import DeepSeekAdapter

    seen: dict = {}

    async def complete(self, req):
        system = req.messages[0]["content"]
        if "You are the lead agent" in system:
            seen["lead_system"], seen["lead_tools"] = system, [t["name"] for t in req.tools or []]
            if not any(m.get("role") == "tool" for m in req.messages):
                return LlmResponse(message={"role": "assistant", "content": [{
                    "type": "tool-call", "id": "d1", "name": "delegate", "arguments": json.dumps({"tasks": [{
                        "id": "activity", "agent": "activity_agent", "question": "Answer the request.",
                        "purpose": "it answers it"}]})}]})
            reply = "Answer: A"
        elif "You review a proposed answer" in system:
            reply = '{"status": "pass", "issues": []}'
        else:
            seen["tools"] = [t["name"] for t in req.tools or []]
            seen["system"] = system
            seen["prompt"] = json.dumps(req.messages, ensure_ascii=False)
            reply = "Yesterday's steps support the first option.\nAnswer: A"
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": reply}]})

    monkeypatch.setattr(DeepSeekAdapter, "complete", complete)
    rows = [{"user_id": 1, "date": date(2025, 3, d), "steps": 1000.0 * d} for d in range(1, 11)]
    item = {"id": "x", "user_id": 1, "today": "2025-03-05", "question": "Hôm qua tôi đi bao nhiêu bước?",
            "options": {"A": "4.000 bước", "B": "5.000 bước"}}
    result = await runner.run_task(task_text(item, rows), provider=fake_provider(), workspace=tmp_path,
                                   now=datetime(2025, 3, 5, 9, 0), data_window=False, output_format="METRIC: x")
    assert {"query_metric", "compare_ranges", "trend_range"} <= set(seen["tools"])
    assert seen["lead_tools"] == ["delegate"]                       # the orchestrator only plans and delegates
    assert "METRIC: x" in seen["lead_system"] and "Analysis window" not in seen["prompt"]
    assert "2025-03-05 09:00" in seen["prompt"] and "steps=" not in seen["prompt"].lower().replace(" ", "")
    assert result.state.choice == "A"
