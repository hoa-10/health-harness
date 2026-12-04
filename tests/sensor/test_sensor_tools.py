import json

from dsh_py.sensor import bundle_from_json, create_sensor_tools, render_input
from dsh_py.sensor.tools import AtArgs, MinutesArgs, SegmentsArgs

DATA = {"kind": "sensor", "timezone": "America/Los_Angeles", "labels": ["sitting", "walking", "at home"],
        "minutes": [["2015-08-26 08:00", ["sitting", "at home"]], ["2015-08-26 08:01", ["sitting"]],
                    ["2015-08-26 08:02", ["sitting"]], ["2015-08-26 08:20", ["walking"]],
                    ["2015-08-26 08:21", ["walking"]], ["2015-08-27 09:00", ["sitting"]]]}
QUESTION = "Intro.\n\n=== QUESTION ===\nDid I sit or walk more?\n\n=== OPTIONS ===\nA. Sitting\nB. Walking\n"


def tools():
    b = bundle_from_json(DATA, QUESTION)
    return b, {t.name: t for t in create_sensor_tools(b, ["label_minutes", "label_segments", "labels_at"])}


def test_minutes_runs_and_moment():
    b, t = tools()
    assert b.options == {"A": "Sitting", "B": "Walking"}
    day = json.loads(t["label_minutes"].execute(MinutesArgs(start="2015-08-26", end="2015-08-26"), None))
    assert day["minutes"] == {"sitting": 3, "walking": 2, "at home": 1} and day["recorded_minutes"] == 5
    runs = json.loads(t["label_segments"].execute(SegmentsArgs(label="Sitting", start="2015-08-26",
                                                               end="2015-08-27"), None))
    assert runs["runs"] == 2 and runs["first_start"] == "2015-08-26 08:00" and runs["longest_span_minutes"] == 3
    at = json.loads(t["labels_at"].execute(AtArgs(time="2015-08-26 08:21", window_minutes=1), None))
    assert at["minutes"] == {"walking": 2}
    assert "=== SENSOR DATA ===" in render_input(QUESTION, b) and "sitting, walking, at home" in render_input(QUESTION, b)
