"""Live chat data: tools over minute rows, and the server's recorder, answer parsing and chart."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dsh_py.live import activity_seconds, bundle_from_json, create_live_tools, render_input
from dsh_py.live.tools import LIVE_TOOLS, CompareArgs, SeriesArgs, StatsArgs, TimelineArgs

spec = importlib.util.spec_from_file_location("live_server", Path(__file__).parents[2] / "apps" / "live" / "server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

ROWS = [{"time": f"2026-12-23 21:0{i}", "activity": a, "hr_mean": hr, "enmo": e, "kcal": 2.0, "fall": f}
        for i, (a, hr, e, f) in enumerate([("sitting", 70, 1, "no"), ("sitting", 72, 1, "no"),
                                           ("sitting 24s -> walking 36s", 85, 40, "no"), ("walking", None, 80, "yes"),
                                           ("walking", 100, 82, None)])]


def run(name, args):
    b = bundle_from_json({"kind": "live", "profile": {"age": 22}, "minutes": ROWS}, "q")
    return json.loads({t.name: t for t in create_live_tools(b, LIVE_TOOLS)}[name].execute(args, None))


def test_tools():
    day = {"start": "2026-12-23", "end": "2026-12-23"}
    s = run("minute_stats", StatsArgs(columns=["hr_mean", "kcal"], **day))
    assert s["recorded_minutes"] == 5 and s["columns"]["hr_mean"]["minutes_with_value"] == 4
    assert s["columns"]["hr_mean"]["max_at"] == "2026-12-23 21:04" and s["columns"]["kcal"]["total"] == 10
    assert run("minute_stats", StatsArgs(columns=["hr_mean"], activity="sitting", **day))["columns"]["hr_mean"]["mean"] == 71
    with pytest.raises(ValueError, match="unknown activity"):
        run("minute_stats", StatsArgs(columns=["hr_mean"], activity="swimming", **day))
    c = run("minute_compare", CompareArgs(columns=["hr_mean"], start_a="2026-12-23", end_a="2026-12-23", activity_a="sitting",
                                          start_b="2026-12-23", end_b="2026-12-23", activity_b="walking"))
    assert c["change"]["hr_mean"]["b_minus_a"] == 29
    assert run("minute_series", SeriesArgs(columns=["hr_mean"], **day))["points"][3]["hr_mean"] is None
    t = run("activity_timeline", TimelineArgs(**day))
    assert t["minutes_per_activity"] == {"walking": 2.6, "sitting": 2.4} and len(t["runs"]) == 2
    assert t["fall_minutes"] == ["2026-12-23 21:03"] and t["minutes_with_fall_detection"] == 4


def test_input_describes_without_values():
    text = render_input("Hôm nay thế nào?", bundle_from_json({"minutes": ROWS, "profile": {"age": 22}}))
    assert "21:00-21:04, 5 minutes" in text and "hr_mean [bpm, 4 min]" in text and "age: 22" in text
    assert activity_seconds(None) == [("unknown", 60)] and activity_seconds("walking") == [("walking", 60)]


def test_answer_and_chart():
    text, columns, period, look = server.split_answer("Nhịp tim **82 bpm**.\n\n**CHART:** `hr_mean`, enmo\n"
                                                "VIEW: compare\n**CAPTION:** Tim nhanh hơn khi đi bộ.\n"
                                                "TIME_RANGE: 2026-12-23 21:00 to 2026-12-23 21:04")
    assert (text, columns, period) == ("Nhịp tim **82 bpm**.", ["hr_mean", "enmo"], ("2026-12-23 21:00", "2026-12-23 21:04"))
    assert look == {"view": "compare", "caption": "Tim nhanh hơn khi đi bộ."}
    assert server.split_answer("ok\nCHART: none\nVIEW: none\nCAPTION: none\nTIME_RANGE: none")[0] == "ok"
    assert server.split_answer("ok\nCHART: none") == ("ok", [], None, {"view": "time", "caption": ""})
    assert server.chart_data(ROWS, ["hr_mean"], *period)["activities"] == [
        {"activity": "walking", "minutes": 2.6, "mean": {"hr_mean": 100}}, {"activity": "sitting", "minutes": 2.4, "mean": {"hr_mean": 71}}]
    c = server.chart_data(ROWS[:2] + ROWS[3:], ["hr_mean"], *period)       # 21:02 was never recorded
    assert [p["hr_mean"] for p in c["points"]] == [70, 72, None, None, 100] and c["points"][2]["activity"] is None
    assert c["points"][3]["fall"] and c["columns"][0]["mean"] == 80.7


def batch(board, t0, n, **extra):
    return {"board": board, "t0_ms": t0 * 1000, **({"pulse": [1.0] * n} if board == "ppg" else {"acc": [[0, 0, 1]] * n}), **extra}


def test_recorder_places_samples_and_rejects_bad_batches(tmp_path):
    r = server.Recorder(server.SqliteStore(str(tmp_path / "x.db")), "me", {})
    now = 29_400_000 * 60 + 90.0                  # 90 s after the start of a minute
    r.add(batch("imu", 29_400_000 * 60 + 55, 500, activity=["sitting", "walking"], fall=[0, 1]), now)   # crosses a minute
    a, b = r.minutes[29_400_000], r.minutes[29_400_001]
    assert np.isnan(a["acc"][2749]).all() and a["acc"][2750, 2] == 1 and b["acc"][249, 2] == 1 and np.isnan(b["acc"][250]).all()
    assert a["activity"][2750] == "sitting" and b["activity"][0] == "walking" and b["fall"][0] == 1 and a["fall"][2750] == 0
    for bad in (batch("ppg", now - 3600, 10), batch("ppg", now + 600, 10), {"board": "x", "t0_ms": now * 1000},
                {"board": "imu", "t0_ms": now * 1000, "acc": [1, 2]}):
        with pytest.raises(ValueError):
            r.add(bad, now)
    x = server.fill_short(np.array([1, np.nan, 3] + [np.nan] * 11 + [5.0]))
    assert x[1] == 2 and np.isnan(x[3:14]).all()


def test_store_replaces_a_minute(tmp_path):
    s = server.SqliteStore(str(tmp_path / "x.db"))
    s.save("me", {"time": "2026-12-23 21:00", "hr_mean": 1}); s.save("me", {"time": "2026-12-23 21:00", "hr_mean": 2})
    assert s.since("me", "2026-12-23") == [{"time": "2026-12-23 21:00", "hr_mean": 2}] and s.since("other", "") == []


def test_supabase_store_pages_and_upserts():
    import httpx
    rows, calls = [{"time": f"t{i:04d}"} for i in range(1500)], []

    def api(request):
        calls.append(request)
        if request.method == "POST":
            return httpx.Response(201)
        at = int(request.url.params["offset"])
        return httpx.Response(200, json=[{"data": r} for r in rows[at:at + 1000]])

    s = server.SupabaseStore("https://x.supabase.co/", "k")
    s.http = httpx.Client(base_url=s.http.base_url, headers=s.http.headers, transport=httpx.MockTransport(api))
    s.save("me", {"time": "2026-12-23 21:00"})
    assert calls[0].url.path == "/rest/v1/live_minutes" and "merge-duplicates" in calls[0].headers["Prefer"]
    assert calls[0].headers["apikey"] == "k" and s.since("me", "t") == rows and len(calls) == 3


def test_fall_alarm_rings_once_per_fall(tmp_path, monkeypatch):
    import queue
    rung = queue.Queue()
    r = server.Recorder(server.SqliteStore(str(tmp_path / "x.db")), "me", {}, alarm=rung.put)
    now = 29_400_000 * 60 + 90.0
    r.add(batch("imu", now - 40, 250, fall=[0, 0, 0, 0, 0]), now)
    fallen = batch("imu", now - 35, 250, fall=[0, 0, 1, 0, 0])
    r.add(fallen, now); r.add(fallen, now)                       # sent twice
    r.add(batch("ppg", now - 35, 250), now)
    assert rung.get(timeout=2) == now - 33
    r.add(batch("imu", now, 50, fall=[1]), now + 5)              # a second fall, 33 s later
    assert rung.get(timeout=2) == now and rung.empty()

    import httpx
    calls = []
    def api(request):
        calls.append(request.content.decode())
        return httpx.Response(500 if len(calls) == 1 else 200, json={})
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    http = httpx.Client(transport=httpx.MockTransport(api))
    monkeypatch.delenv("PUSHOVER_TOKEN", raising=False)
    assert not server.fall_alarm(now, http) and not calls
    monkeypatch.setenv("PUSHOVER_TOKEN", "t"); monkeypatch.setenv("PUSHOVER_USER", "u")
    assert server.fall_alarm(now, http) and len(calls) == 2 and "priority=2" in calls[1]
