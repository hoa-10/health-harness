"""The four survey tools on real WearableQA users, and the survey protocols' lead tool sets."""
import json
from pathlib import Path

import pandas as pd
import pytest

from dsh_py.wearable.data import bundle_from_json
from dsh_py.wearable.tools import SURVEY_TOOLS, create_wearable_tools

SPLIT = Path(__file__).resolve().parents[1] / "data" / "wearableqa_split.parquet"


@pytest.fixture(scope="module")
def tools():
    rows = pd.read_parquet(SPLIT).set_index("id")
    row = rows.loc["pop_user_92_2025-08-30"]
    defs = create_wearable_tools(bundle_from_json(row.data, row.question), SURVEY_TOOLS)
    return {d.name: d for d in defs}


def call(tools, name, **args):
    d = tools[name]
    return json.loads(d.execute(d.parameters(**args), None))


def test_level_shape_deviations_relationships(tools):
    level = call(tools, "survey_level", metrics=["rhr"], compare_to="previous_28")
    assert level["metrics"][0]["mean"] == 46.11 and "blood" in level
    assert call(tools, "survey_level")["metrics"] == []            # blood-only questions

    shape = call(tools, "survey_shape", metric="sleep_duration")
    assert len(shape["daily_values"]) == 28 and shape["level_segments"][0]["mean"] == 7.53

    dev = call(tools, "survey_deviations", metric="rhr", reference="history", center="median", spread="nmad", k=2)
    assert dev["n_below"] == 10 and all("settled_on" not in r for r in dev["runs"])

    pair = call(tools, "survey_relationships", metrics=["rhr", "avg_stress_level"], max_lag=3)
    assert pair["same_day"]["r"] == 0.568 and pair["strongest"]["timing"] == "same day"
    assert len(pair["by_timing"]) == 7 and pair["same_day"]["p"] < 0.01

    many = call(tools, "survey_relationships", max_lag=3)
    rs = [abs(p["strongest"]["r"]) for p in many["pairs"]]
    assert rs == sorted(rs, reverse=True) and len(rs) == 15 and many["pairs_not_shown"] > 0

    groups = call(tools, "survey_relationships", groups=[["steps", "active_burn", "exercise_hours"]])
    assert groups["groups"][0]["mean_abs_r"] > 0.6


def test_survey_protocols():
    from eval.end2end.eval_e2e import ablation_config
    assert ablation_config("survey").lead_tools == SURVEY_TOOLS
    assert ablation_config("survey_plan").force_plan
    assert "survey_shape" not in ablation_config("survey_no_shape").lead_tools
    from dsh_py.orchestration.lead import LEAD_MEASURE_TOOLS
    assert ablation_config("single").lead_tools == LEAD_MEASURE_TOOLS
