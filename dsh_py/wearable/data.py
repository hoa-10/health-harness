"""Wearable input: metric registry, metric-name resolution, and the parsed bundle.

Parses the WearableQA "row" text (USER PROFILE, SENSOR DATA one line per day,
BLOOD BIOMARKER PANEL, COHORT REFERENCE, QUESTION, OPTIONS). The most recent
28-day window is the last 28 calendar days of the record; everything earlier
is history.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from datetime import date, timedelta
from typing import Any, Literal

Domain = Literal["activity", "sleep", "cardio"]
Scope = Literal["window", "history"]
WINDOW_DAYS = 28


@dataclass(frozen=True)
class Metric:
    id: str
    display: str               # name used in the SENSOR DATA lines
    unit: str
    domain: Domain
    better: Literal["higher", "lower"] | None   # favourable direction, None if U-shaped/neutral
    aliases: tuple[str, ...] = ()


METRICS: dict[str, Metric] = {m.id: m for m in (
    Metric("steps", "Steps", "steps", "activity", "higher", ("stepcount", "dailysteps", "dailystepcount", "dailyactivity", "activityvolume", "dailyactivityvolume", "stepvolume", "dailystepvolume")),
    Metric("active_burn", "Active Cal", "kcal", "activity", "higher",
           ("activecal", "activecalories", "activeenergy", "activeburn")),
    Metric("bmr_burn", "BMR Cal", "kcal", "activity", None, ("bmrcal", "bmr", "bmrcalories", "basalcalories")),
    Metric("exercise_count", "Ex Count", "sessions", "activity", "higher", ("excount", "exercises")),
    Metric("exercise_hours", "Ex Hours", "h", "activity", "higher", ("exhours", "exerciseduration")),
    Metric("exercise_mets", "Ex METs", "METs", "activity", "higher", ("exmets", "mets", "exerciseintensity")),
    Metric("exercise_avg_hr", "Ex Avg HR", "bpm", "activity", None, ("exavghr", "exerciseheartrate", "exercisehr")),
    Metric("sleep_duration", "Sleep(h)", "h", "sleep", None, ("sleeph", "sleep", "sleephours", "sleeptime")),
    Metric("sleep_efficiency", "Sleep Eff", "ratio", "sleep", "higher", ("sleepeff",)),
    Metric("deep_percentage", "Deep%", "%", "sleep", "higher", ("deep", "deepsleep", "deeppct")),
    Metric("rem_percentage", "REM%", "%", "sleep", None, ("rem", "remsleep", "rempct")),
    Metric("bed_time_std", "Bedtime Std(min)", "min", "sleep", "lower",
           ("bedtimestdmin", "bedtimestd", "bedtimevariability", "bedtimeregularity")),
    Metric("rhr", "RHR", "bpm", "cardio", "lower", ("restingheartrate", "restinghr")),
    Metric("hrv", "HRV", "ms", "cardio", "higher", ("heartratevariability",)),
    Metric("avg_stress_level", "Stress", "score", "cardio", "lower", ("stress", "stresslevel", "avgstress")),
    Metric("vo2max", "VO2max", "ml/kg/min", "cardio", "higher", ("vo2",)),
)}
DOMAINS: dict[str, tuple[str, ...]] = {
    d: tuple(m.id for m in METRICS.values() if m.domain == d) for d in ("activity", "sleep", "cardio")
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_LOOKUP: dict[str, str] = {}
for _m in METRICS.values():
    for _name in (_m.id, _m.display, *_m.aliases):
        _LOOKUP[_key(_name)] = _m.id


def resolve_metric(name: str) -> str:
    """Canonical metric id for a canonical name, a SENSOR DATA display name or a
    common synonym ('Active Cal', 'active_burn', 'active calories' -> 'active_burn')."""
    metric = _LOOKUP.get(_key(name))
    if metric is None:
        raise ValueError(f"unknown metric {name!r}; known: {', '.join(METRICS)}")
    return metric


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


@dataclass
class WearableBundle:
    profile: dict[str, Any] = field(default_factory=dict)
    values: dict[str, dict[date, float]] = field(default_factory=dict)   # metric -> {day: value}
    blood: dict[str, float] = field(default_factory=dict)
    cohort: dict[str, dict[str, float]] = field(default_factory=dict)  # metric -> {p10.., _min, _max}
    question: str = ""
    options: dict[str, str] = field(default_factory=dict)              # letter -> text

    @cached_property
    def end(self) -> date | None:
        # cached: read after parsing, never mutated afterwards
        days = [d for series in self.values.values() for d in series]
        return max(days) if days else None

    @property
    def window_start(self) -> date | None:
        return self.end - timedelta(days=WINDOW_DAYS - 1) if self.end else None

    def window(self, metric: str) -> list[tuple[date, float | None]]:
        """Every calendar day of the 28-day window, None where nothing was recorded."""
        if self.end is None:
            return []
        series = self.values.get(metric, {})
        return [(d, series.get(d)) for d in (self.window_start + timedelta(days=i) for i in range(WINDOW_DAYS))]

    def window_values(self, metric: str) -> list[float]:
        return [v for _, v in self.window(metric) if v is not None]

    def history(self, metric: str) -> list[tuple[date, float]]:
        """Recorded days before the window, oldest first."""
        start = self.window_start
        series = self.values.get(metric, {})
        return sorted((d, v) for d, v in series.items() if start is None or d < start)

    def history_values(self, metric: str) -> list[float]:
        return [v for _, v in self.history(metric)]


_SECTION = re.compile(r"^=== (.+?) ===\s*$", re.M)
_DAY = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}):\s*(.*)$")


def _sections(text: str) -> dict[str, tuple[int, int, str]]:
    """Section title (upper-case, before any parenthesis) -> (start, end, body)."""
    heads = list(_SECTION.finditer(text))
    out: dict[str, tuple[int, int, str]] = {}
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        title = m.group(1).split("(")[0].strip().upper()
        out[title] = (m.start(), end, text[m.end():end])
    return out


def parse_wearable_input(text: str) -> WearableBundle | None:
    """Parse WearableQA row-format input; None when the text is not in that format."""
    sections = _sections(text)
    if "SENSOR DATA" not in sections and "QUESTION" not in sections:
        return None
    b = WearableBundle()
    if "USER PROFILE" in sections:
        for part in sections["USER PROFILE"][2].strip().split(","):
            if ":" in part:
                k, v = (s.strip() for s in part.split(":", 1))
                b.profile[k.lower()] = _number(v) if _number(v) is not None else v
    if "SENSOR DATA" in sections:
        for line in sections["SENSOR DATA"][2].splitlines():
            m = _DAY.match(line)
            if not m:
                continue
            day = date.fromisoformat(m.group(1))
            for pair in m.group(2).split(","):
                if "=" not in pair:
                    continue
                k, v = (s.strip() for s in pair.split("=", 1))
                value = _number(v)
                try:
                    metric = resolve_metric(k)
                except ValueError:
                    continue
                if value is not None:
                    b.values.setdefault(metric, {})[day] = value
    if "BLOOD BIOMARKER PANEL" in sections:
        for k, v in re.findall(r"([a-z0-9_]+):\s*([-\d.]+|nan)", sections["BLOOD BIOMARKER PANEL"][2]):
            if (value := _number(v)) is not None:
                b.blood[k] = value
    if "COHORT REFERENCE" in sections:
        for line in sections["COHORT REFERENCE"][2].splitlines():
            m = re.match(r"\s*([a-z0-9_]+):\s*(.*)$", line)
            if not m:
                continue
            refs = {k: _number(v) for k, v in re.findall(r"(_?[a-z0-9]+)=([-\d.]+)", m.group(2))}
            try:
                b.cohort[resolve_metric(m.group(1))] = {k: v for k, v in refs.items() if v is not None}
            except ValueError:
                continue
    if "QUESTION" in sections:
        b.question = sections["QUESTION"][2].strip()
    if "OPTIONS" in sections:
        for m in re.finditer(r"^\s*([A-J])\.\s*(.+?)\s*$", sections["OPTIONS"][2], re.M):
            b.options[m.group(1)] = m.group(2)
    return b


def describe_data(b: WearableBundle, window: bool = True) -> str:
    """One paragraph standing in for the raw daily lines. window=False describes the whole record
    without the 28-day analysis window (questions about any period, dated by the clock)."""
    if b.end is None:
        return "No daily sensor data is recorded for this user."
    first = min(d for series in b.values.values() for d in series)
    if not window:
        return "\n".join([
            f"Daily records from {first} to {b.end}; days without a record are simply missing.",
            "Data profile (pass these metric ids to the tools):",
            "- recorded: " + ", ".join(f"{m} [{METRICS[m].display}: {len(b.values[m])} days, "
                                       f"{min(b.values[m])} to {max(b.values[m])}]" for m in METRICS if b.values.get(m)),
            "The raw daily values are not shown here: read them with the data tools, giving the dates the question "
            "is about.",
        ])
    recorded = [m for m in METRICS if b.window_values(m)]
    sparse = [m for m in recorded if len(b.window_values(m)) < WINDOW_DAYS // 2]
    history_only = [m for m in METRICS if b.values.get(m) and m not in recorded]
    asked_missing = [m for m in mentioned_metrics(b.question) if m not in recorded]
    lines = [
        f"Daily records from {first} to {b.end}. Analysis window: the last {WINDOW_DAYS} days "
        f"({b.window_start} to {b.end}); everything earlier is history.",
        "Data profile (pass these metric ids to the tools):",
        # no double quotes here: models copy these names into JSON plans without escaping them
        "- recorded: " + ", ".join(f"{m} [{METRICS[m].display}: {len(b.window_values(m))}/{WINDOW_DAYS} days "
                                   f"in window, {len(b.values[m])} in total]" for m in recorded),
    ]
    if sparse:
        lines.append("- sparse in the window (results less reliable): " + ", ".join(sparse))
    if history_only:
        lines.append("- history only, no window values: " + ", ".join(history_only)
                     + " - not measurable in the window, but their expected window trajectory can be estimated "
                       "from how the recorded metrics moved with them in the history before the window")
    if asked_missing:
        lines.append("- asked about but NOT recorded in the window: " + ", ".join(asked_missing)
                     + " - their values cannot be measured; estimate their trajectory from linked recorded "
                       "metrics (measured over the history, where both were recorded) or report them as missing")
    cohort = ", ".join(m for m in METRICS if m in b.cohort) or "none"
    lines.append(f"- also supplied: profile {'yes' if b.profile else 'no'}, blood panel {'yes' if b.blood else 'no'}, "
                 f"cohort reference (population percentiles) only for: {cohort}")
    lines.append("The raw daily values are not shown here: read them with the data tools.")
    return "\n".join(lines)


def compact_input(text: str, b: WearableBundle, window: bool = True) -> str:
    """The input with the raw SENSOR DATA lines replaced by `describe_data`."""
    sections = _sections(text)
    if "SENSOR DATA" not in sections:
        return text
    start, end, _ = sections["SENSOR DATA"]
    return f"{text[:start]}=== SENSOR DATA ===\n{describe_data(b, window)}\n\n{text[end:]}"


def bundle_to_json(b: WearableBundle) -> dict[str, Any]:
    """The bundle's data as JSON: profile, daily rows (metric ids), blood panel, cohort; null when absent."""
    days = sorted({d for series in b.values.values() for d in series})
    return {
        "profile": b.profile or None,
        "daily": [{"date": d.isoformat(), **{m: s[d] for m, s in b.values.items() if d in s}} for d in days] or None,
        "blood": b.blood or None,
        "cohort": b.cohort or None,
    }


def bundle_from_json(data: dict[str, Any] | str, question_text: str = "") -> WearableBundle:
    """A bundle from the JSON data (see bundle_to_json) and the question text (QUESTION / OPTIONS)."""
    data = json.loads(data) if isinstance(data, str) else data
    b = parse_wearable_input(question_text) or WearableBundle() if question_text else WearableBundle()
    b.profile = dict(data.get("profile") or {})
    for row in data.get("daily") or []:
        day = date.fromisoformat(row["date"])
        for m, v in row.items():
            if m != "date" and v is not None:
                b.values.setdefault(resolve_metric(m), {})[day] = float(v)
    b.blood = {k: float(v) for k, v in (data.get("blood") or {}).items() if v is not None}
    b.cohort = {resolve_metric(m): dict(refs) for m, refs in (data.get("cohort") or {}).items()}
    return b


def _fmt(v: Any) -> str:
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def render_input(question_text: str, b: WearableBundle, window: bool = True) -> str:
    """The model's input for JSON data: the question text with the supplied context shown directly (profile,
    blood panel, cohort reference) and the daily records described, not listed (read through the tools)."""
    parts = []
    if b.profile:
        parts.append("=== USER PROFILE ===\n  " + ", ".join(
            f"{k}: {_fmt(v)}" for k, v in b.profile.items()))
    parts.append("=== SENSOR DATA ===\n" + describe_data(b, window))
    if b.blood:
        parts.append("=== BLOOD BIOMARKER PANEL ===\n " + ", ".join(f"{k}: {_fmt(v)}" for k, v in b.blood.items()))
    if b.cohort:
        parts.append("=== COHORT REFERENCE (population percentiles) ===\n" + "\n".join(
            f"  {m}: " + ", ".join(f"{k}={_fmt(v)}" for k, v in refs.items()) for m, refs in b.cohort.items()))
    context = "\n\n".join(parts) + "\n\n"
    at = question_text.find("=== QUESTION")
    return question_text[:at] + context + question_text[at:] if at >= 0 else context + question_text


def mentioned_metrics(text: str) -> list[str]:
    """Metric ids named in free text (id, display name or alias, up to 3 words long)."""
    words = re.findall(r"[a-z0-9_]+", text.lower())
    found: list[str] = []
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            m = _LOOKUP.get(_key("".join(words[i:i + n])))
            if m and m not in found:
                found.append(m)
    return found
