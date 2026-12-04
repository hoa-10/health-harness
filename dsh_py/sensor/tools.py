"""Tools over minute-level label records: minutes per label in a time span, the runs of one label, the labels
around a moment, and Python over the records. They return measurements only; the agent reads the question."""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Collection

from pydantic import BaseModel, Field

from dsh_py.engine.infra.shell.base import ShellExecRequest
from dsh_py.engine.tools.schema import ToolDefinition, ToolRunContext, define_tool
from dsh_py.sensor.data import SensorBundle, parse_time

SENSOR_TOOLS: tuple[str, ...] = ("label_minutes", "label_segments", "labels_at", "run_python")
SENSOR_LEAD_TOOLS: tuple[str, ...] = SENSOR_TOOLS
_START = "Start, local time: 'YYYY-MM-DD HH:MM', or 'YYYY-MM-DD' for the start of that day."
_END = "End, local time, inclusive: 'YYYY-MM-DD HH:MM', or 'YYYY-MM-DD' for the end of that day."


class MinutesArgs(BaseModel):
    start: str = Field(description=_START)
    end: str = Field(description=_END)
    labels: list[str] | None = Field(default=None, description="Labels to count; omit for every label reported.")


class SegmentsArgs(BaseModel):
    label: str = Field(description="One label from the data description.")
    start: str = Field(description=_START)
    end: str = Field(description=_END)
    max_gap_minutes: int = Field(default=5, ge=1, le=120,
                                 description="Reported minutes this close are joined into one run.")


class AtArgs(BaseModel):
    time: str = Field(description="The moment, local time: 'YYYY-MM-DD HH:MM'.")
    window_minutes: int = Field(default=5, ge=0, le=120, description="Look this many minutes before and after.")


class PythonArgs(BaseModel):
    code: str = Field(description="Python 3 source. The records are in minutes.csv in the working directory: "
                                  "columns time (local, 'YYYY-MM-DD HH:MM') and labels (reported labels joined by ';').")
    timeout_seconds: float = Field(default=60, gt=0, le=300)


def _fmt(t) -> str:
    return t.strftime("%Y-%m-%d %H:%M")


def create_sensor_tools(bundle: SensorBundle | None, names: Collection[str], *, fs: Any = None, shell: Any = None,
                        work_dir: Path | None = None) -> list[ToolDefinition]:
    unknown = sorted(set(names) - set(SENSOR_TOOLS))
    if unknown:
        raise ValueError(f"unknown sensor tools {unknown}")

    def data() -> SensorBundle:
        if bundle is None:
            raise ValueError("no sensor records were supplied with this input")
        return bundle

    def span(a) -> tuple:
        start, end = parse_time(a.start), parse_time(a.end, end=True)
        if end < start:
            raise ValueError("end is before start")
        return start, end

    def label_minutes(a: MinutesArgs) -> dict:
        b = data()
        start, end = span(a)
        rows = b.between(start, end)
        wanted = [b.label(x) for x in a.labels] if a.labels else None
        counts = {label: sum(label in ls for _, ls in rows) for label in (wanted or b.labels)}
        if wanted is None:
            counts = {k: v for k, v in counts.items() if v}
        return {"from": _fmt(start), "to": _fmt(end), "recorded_minutes": len(rows),
                "minutes": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}

    def label_segments(a: SegmentsArgs) -> dict:
        b = data()
        start, end = span(a)
        label = b.label(a.label)
        runs: list[list] = []
        for t, ls in b.between(start, end):
            if label not in ls:
                continue
            if runs and t - runs[-1][1] <= timedelta(minutes=a.max_gap_minutes):
                runs[-1][1] = t
                runs[-1][2] += 1
            else:
                runs.append([t, t, 1])
        segs = [{"start": _fmt(s), "end": _fmt(e), "span_minutes": int((e - s).total_seconds() // 60) + 1,
                 "reported_minutes": n} for s, e, n in runs]
        return {"label": label, "from": _fmt(start), "to": _fmt(end), "runs": len(segs),
                "reported_minutes": sum(s["reported_minutes"] for s in segs),
                "first_start": segs[0]["start"] if segs else None, "last_end": segs[-1]["end"] if segs else None,
                "longest_span_minutes": max((s["span_minutes"] for s in segs), default=0),
                "segments": segs[:80], **({"segments_omitted": len(segs) - 80} if len(segs) > 80 else {})}

    def labels_at(a: AtArgs) -> dict:
        b = data()
        at = parse_time(a.time)
        w = timedelta(minutes=a.window_minutes)
        rows = b.between(at - w, at + w)
        counts: dict[str, int] = {}
        for _, ls in rows:
            for label in ls:
                counts[label] = counts.get(label, 0) + 1
        nearest = min(b.minutes, key=lambda r: abs(r[0] - at), default=None)
        return {"time": _fmt(at), "from": _fmt(at - w), "to": _fmt(at + w), "recorded_minutes": len(rows),
                "minutes": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
                "nearest_record": {"time": _fmt(nearest[0]), "labels": sorted(nearest[1])} if nearest else None}

    async def run_python(a: PythonArgs) -> dict:
        if fs is None or shell is None or work_dir is None:
            raise ValueError("code execution is not available in this context")
        b = data()
        fs.write_text(str(work_dir / "minutes.csv"), "time,labels\n" + "\n".join(
            f"{_fmt(t)},{';'.join(sorted(ls))}" for t, ls in b.minutes))
        script = work_dir / "script.py"
        fs.write_text(str(script), a.code)
        exe = "python" if os.environ.get("DSH_PYTHON_DIR") else f'"{sys.executable}"'
        res = await shell.run(ShellExecRequest(command=f'{exe} "{script}"', workdir=str(work_dir),
                                               timeout_seconds=a.timeout_seconds))
        return {"exit_code": res.exit_code, "stdout": res.stdout[-8000:], "stderr": res.stderr[-4000:],
                "timed_out": res.timed_out}

    specs: dict[str, tuple[str, type[BaseModel], Callable[[Any], Any]]] = {
        "label_minutes": ("Minutes each label was reported between two local times, with the minutes recorded in "
                          "that span. Use for how long, how much, whether at all, or which label more.",
                          MinutesArgs, label_minutes),
        "label_segments": ("The runs of one label between two local times (reported minutes joined across short "
                           "gaps): each run's start, end and length, the number of runs, the first start, the last "
                           "end and the longest run. Use for when something started or ended, how often, or its "
                           "longest stretch.",
                           SegmentsArgs, label_segments),
        "labels_at": ("The labels reported around one local moment (minutes of each within the window) and the "
                      "nearest record. Use for what the user was doing at a given time.",
                      AtArgs, labels_at),
        "run_python": ("Run Python code in your sandboxed work directory against minutes.csv. Use when a "
                       "computation the other tools do not return is needed; do not count long lists by hand.",
                       PythonArgs, run_python),
    }
    tools = []
    for name in names:
        description, params, fn = specs[name]
        is_async = name == "run_python"

        def execute_sync(args: BaseModel, ctx: ToolRunContext, fn=fn) -> str:
            return json.dumps(fn(args), ensure_ascii=False, default=str)

        async def execute_async(args: BaseModel, ctx: ToolRunContext, fn=fn) -> str:
            return json.dumps(await fn(args), ensure_ascii=False, default=str)

        tools.append(define_tool(name, description, params, execute_async if is_async else execute_sync,
                                 is_concurrency_safe=not is_async, execution_kind="async" if is_async else "thread",
                                 timeout_seconds=300 if is_async else 10))
    return tools
