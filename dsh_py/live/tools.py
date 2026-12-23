"""Measurements over per-minute device records. Numbers only; the agent interprets them. There is no Python tool
here: this input is served to the public internet, and model-written code must not run on that server."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Collection, Literal

from pydantic import BaseModel, Field

from dsh_py.engine.tools.schema import ToolDefinition, define_tool
from dsh_py.live.data import COLUMNS, LiveBundle, activity_seconds
from dsh_py.sensor.data import parse_time

LIVE_TOOLS: tuple[str, ...] = ("minute_stats", "minute_compare", "minute_series", "activity_timeline")
Column = Literal[tuple(COLUMNS)]
_START = "Start, local time: 'YYYY-MM-DD HH:MM', or 'YYYY-MM-DD' for the start of that day."
_END = "End, local time, inclusive: 'YYYY-MM-DD HH:MM', or 'YYYY-MM-DD' for the end of that day."
_ACT = ("Only minutes spent entirely in this activity (as named by activity_timeline), e.g. sitting; omit for all "
        "minutes.")


class StatsArgs(BaseModel):
    columns: list[Column] = Field(min_length=1, description="Column ids.")
    start: str = Field(description=_START)
    end: str = Field(description=_END)
    activity: str | None = Field(default=None, description=_ACT)


class CompareArgs(BaseModel):
    columns: list[Column] = Field(min_length=1, description="Column ids.")
    start_a: str = Field(description="Period A. " + _START)
    end_a: str = Field(description="Period A. " + _END)
    start_b: str = Field(description="Period B. " + _START)
    end_b: str = Field(description="Period B. " + _END)
    activity_a: str | None = Field(default=None, description="Period A. " + _ACT)
    activity_b: str | None = Field(default=None, description="Period B. " + _ACT)


class SeriesArgs(BaseModel):
    columns: list[Column] = Field(min_length=1, max_length=4, description="Up to 4 column ids.")
    start: str = Field(description=_START)
    end: str = Field(description=_END)


class TimelineArgs(BaseModel):
    start: str = Field(description=_START)
    end: str = Field(description=_END)


def _fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M")


def _stats(rows: list[tuple[datetime, dict]], column: str) -> dict[str, Any]:
    have = [(t, float(r[column])) for t, r in rows if r.get(column) is not None]
    out: dict[str, Any] = {"unit": COLUMNS[column][0], "minutes_with_value": len(have)}
    if have:
        values = [v for _, v in have]
        low, high = min(have, key=lambda x: x[1]), max(have, key=lambda x: x[1])
        out |= {"mean": round(sum(values) / len(values), 2), "min": round(low[1], 2), "min_at": _fmt(low[0]),
                "max": round(high[1], 2), "max_at": _fmt(high[0]),
                "first": round(values[0], 2), "last": round(values[-1], 2)}
        if column in ("kcal", "active_seconds"):
            out["total"] = round(sum(values), 1)
    return out


def create_live_tools(bundle: LiveBundle | None, names: Collection[str]) -> list[ToolDefinition]:
    if unknown := sorted(set(names) - set(LIVE_TOOLS)):
        raise ValueError(f"unknown live tools {unknown}")

    def rows(start: str, end: str, activity: str | None = None) -> tuple[datetime, datetime, list]:
        if bundle is None:
            raise ValueError("no device records were supplied with this input")
        s, e = parse_time(start), parse_time(end, end=True)
        if e < s:
            raise ValueError("end is before start")
        found = bundle.between(s, e)
        if activity:
            known = {n for _, r in bundle.minutes for n, _ in activity_seconds(r.get("activity"))}
            if activity not in known:
                raise ValueError(f"unknown activity {activity!r}; recorded: {', '.join(sorted(known))}")
            found = [(t, r) for t, r in found if [n for n, _ in activity_seconds(r.get("activity"))] == [activity]]
        return s, e, found

    def period(columns: list[str], start: str, end: str, activity: str | None) -> dict[str, Any]:
        s, e, found = rows(start, end, activity)
        return {"from": _fmt(s), "to": _fmt(e), **({"activity": activity} if activity else {}),
                "recorded_minutes": len(found), "columns": {c: _stats(found, c) for c in columns}}

    def minute_stats(a: StatsArgs) -> dict:
        return period(a.columns, a.start, a.end, a.activity)

    def minute_compare(a: CompareArgs) -> dict:
        x, y = period(a.columns, a.start_a, a.end_a, a.activity_a), period(a.columns, a.start_b, a.end_b, a.activity_b)
        change = {}
        for c in a.columns:
            m, n = x["columns"][c].get("mean"), y["columns"][c].get("mean")
            change[c] = None if m is None or n is None else {
                "b_minus_a": round(n - m, 2), "percent": round(100 * (n - m) / m, 1) if m else None}
        return {"a": x, "b": y, "change": change}

    def minute_series(a: SeriesArgs) -> dict:
        s, e, found = rows(a.start, a.end)
        step = max(1, -(-len(found) // 60))     # at most 60 points: longer periods are averaged in equal groups
        points = []
        for i in range(0, len(found), step):
            group = found[i:i + step]
            point: dict[str, Any] = {"time": _fmt(group[0][0])}
            for c in a.columns:
                v = [float(r[c]) for _, r in group if r.get(c) is not None]
                point[c] = round(sum(v) / len(v), 2) if v else None
            points.append(point)
        return {"from": _fmt(s), "to": _fmt(e), "recorded_minutes": len(found), "minutes_per_point": step,
                "points": points}

    def activity_timeline(a: TimelineArgs) -> dict:
        s, e, found = rows(a.start, a.end)
        seconds: dict[str, int] = {}
        runs: list[dict[str, Any]] = []
        last = None
        for t, r in found:
            gap = last is not None and (t - last).total_seconds() > 60
            last = t
            for i, (name, sec) in enumerate(activity_seconds(r.get("activity"))):
                seconds[name] = seconds.get(name, 0) + sec
                if runs and runs[-1]["activity"] == name and not (gap and i == 0):
                    runs[-1]["seconds"] += sec
                    runs[-1]["last_minute"] = _fmt(t)
                else:
                    runs.append({"activity": name, "first_minute": _fmt(t), "last_minute": _fmt(t), "seconds": sec})
        checked = [(t, r) for t, r in found if r.get("fall") is not None]
        return {"from": _fmt(s), "to": _fmt(e), "recorded_minutes": len(found),
                "minutes_per_activity": {k: round(v / 60, 1) for k, v in sorted(seconds.items(), key=lambda x: -x[1])},
                "runs": runs[-60:], **({"earlier_runs_omitted": len(runs) - 60} if len(runs) > 60 else {}),
                "minutes_with_fall_detection": len(checked),
                "fall_minutes": [_fmt(t) for t, r in checked if r["fall"] == "yes"]}

    specs = {
        "minute_stats": ("Mean, lowest and highest value (with their times), first and last value of columns over a "
                         "period, optionally only for one activity (e.g. heart rate while sitting).",
                         StatsArgs, minute_stats),
        "minute_compare": ("The same statistics for two periods, or two activities, and the change of the mean from A "
                           "to B.", CompareArgs, minute_compare),
        "minute_series": ("The values of columns over time, in order (averaged into at most 60 points). Use for how "
                          "something developed; use minute_stats for averages and extremes.",
                          SeriesArgs, minute_series),
        "activity_timeline": ("Minutes spent in each recognised activity, the activities in time order, and the "
                              "minutes in which a fall was detected.", TimelineArgs, activity_timeline),
    }
    tools = []
    for name in names:
        description, params, fn = specs[name]

        def execute(args: BaseModel, ctx: Any, fn=fn) -> str:
            return json.dumps(fn(args), ensure_ascii=False)

        tools.append(define_tool(name, description, params, execute, is_concurrency_safe=True,
                                 execution_kind="thread", timeout_seconds=10))
    return tools
