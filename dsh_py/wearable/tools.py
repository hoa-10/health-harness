
from __future__ import annotations

import json
import math
import os
import statistics
import sys
from itertools import combinations
from statistics import NormalDist
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Collection, Literal

from pydantic import BaseModel, Field

from dsh_py.engine.infra.shell.base import ShellExecRequest
from dsh_py.engine.tools.schema import ToolDefinition, ToolRunContext, define_tool
from dsh_py.wearable import analysis as an
from dsh_py.wearable.data import METRICS, WearableBundle, resolve_metric


def _numbers_only(result: dict, measured: str, labels: tuple[str, ...]) -> dict:
    """Drop the category a fixed threshold derived from the numbers; the agent reads the numbers itself.
    A result without its measurement (no data, no reference) keeps its status as it is."""
    return {k: v for k, v in result.items() if k not in labels} if measured in result else result

GROUPS: dict[str, tuple[str, ...]] = {
    "A": ("query_metric",),                                                               # data access
    "B": ("cohort_position", "compare_periods", "compare_ranges", "trend_range"),          # levels and comparisons
    "C": ("change_point",),                                                               # level shifts
    "F": ("run_python",),                                                                 # custom computation
    "G": ("correlation_table", "pairwise_correlations"),                                  # relationships
    "H": ("deviation_runs", "trajectory_profile"),                                        # patterns over time
    "I": ("blood_derived",),                                                              # blood indices
    "L": ("analyze_metric", "analyze_relationship"),                                      # one-call surveys
    "S": ("survey_level", "survey_shape", "survey_deviations", "survey_relationships"),   # survey-tool lead
}
SURVEY_TOOLS: tuple[str, ...] = GROUPS["S"]
WEARABLE_TOOLS: tuple[str, ...] = tuple(t for names in GROUPS.values() for t in names)
ALL_METRICS: tuple[str, ...] = tuple(METRICS)

# every agent's input lists the metric ids once (its data profile); schemas are resent with every call
_METRIC = "Metric id from the data profile in the input (a display name also works)."
_PERIODS = Literal["window", "first_half", "second_half", "last_7", "prior_21", "history", "previous_28"]


class NoArgs(BaseModel):
    pass


class MetricArg(BaseModel):
    metric: str = Field(description=_METRIC)


class QueryArgs(MetricArg):
    start_date: date = Field(description="First day of the range (YYYY-MM-DD), inclusive.")
    end_date: date = Field(description="Last day of the range (YYYY-MM-DD), inclusive.")
    operation: Literal["values", "summary", "mean", "median", "sum", "min", "max", "count"] = Field(
        default="summary", description="values = the daily values (ranges up to 92 days); summary = n, mean, median "
                                       "and the min and max days; min / max also give their date; count = days "
                                       "meeting comparator + threshold.")
    # Do not encode "not used" as an empty enum member. Gemini's function
    # declaration validator rejects empty enum strings before the model gets a
    # chance to call any tool. Null/omitted expresses the optional value in a
    # provider-neutral way and the analysis layer already treats it as absent.
    comparator: Literal["<", "<=", ">", ">="] | None = Field(default=None, description="For count only.")
    threshold: float | None = Field(default=None, description="For count only, in the metric's unit.")
    group_by: Literal["none", "month", "week"] = Field(
        default="none", description="Apply the operation per calendar month or ISO week instead of once.")


class CompareRangesArgs(MetricArg):
    start_date: date = Field(description="First day of the range of interest (YYYY-MM-DD), inclusive.")
    end_date: date = Field(description="Last day of the range of interest, inclusive.")
    base_start_date: date = Field(description="First day of the range to compare against, inclusive.")
    base_end_date: date = Field(description="Last day of the range to compare against, inclusive.")


class RangeArgs(MetricArg):
    start_date: date = Field(description="First day of the range (YYYY-MM-DD), inclusive.")
    end_date: date = Field(description="Last day of the range (YYYY-MM-DD), inclusive.")


class MetricsArg(BaseModel):
    metrics: list[str] | None = Field(default=None, description="Metrics to include; omit for all permitted metrics.")


class PositionArgs(BaseModel):
    metric: str | None = Field(default=None, description=_METRIC)
    metrics: list[str] | None = Field(default=None, description="Several metrics at once, instead of `metric`.")
    stat: Literal["mean", "median"] = "mean"


class PeriodArgs(MetricArg):
    period_a: _PERIODS = Field(description="Period of interest (window = most recent 28 days; halves are of the window).")
    period_b: _PERIODS = Field(description="Baseline period.")


class DeviationArgs(MetricArg):
    reference: _PERIODS = Field(description="Period whose values define the usual level (window = most recent 28 "
                                            "days; halves, last_7 and prior_21 are parts of it; history = before it).")
    center: Literal["median", "mean"] = Field(description="Center of the band.")
    spread: Literal["nmad", "sd"] = Field(description="Spread unit of the band (normalized MAD or standard deviation).")
    k: float = Field(gt=0, description="Band half-width in spread units, as the question defines it.")
    evaluate: Literal["window", "first_half", "second_half", "last_7", "prior_21"] = Field(
        default="window", description="Part of the window whose days are checked against the band.")


class PairArgs(BaseModel):
    metric_a: str = Field(description=_METRIC)
    metric_b: str = Field(description=_METRIC)


class LagArgs(PairArgs):
    max_lag: int = Field(default=3, ge=0, le=7)


_RELATION_PERIOD = Field(default="window", description="window = the 28-day analysis window; history = the recorded "
                                                       "days before it (where a metric missing from the window may "
                                                       "still have records).")


class RelationArgs(LagArgs):
    period: Literal["window", "history"] = _RELATION_PERIOD


class PairwiseArgs(MetricsArg):
    period: Literal["window", "history"] = _RELATION_PERIOD
    max_lag: int = Field(default=0, ge=0, le=7, description="Also report every lag up to this many days (0 = same day).")
    groups: list[list[str]] | None = Field(default=None, description="Instead of all pairs: groups of 3+ metrics; "
                                           "each gets its same-day pairs with their mean and smallest |r|.")


METRIC_ANALYSES = ("summary", "history", "baseline", "cohort", "trend", "shifts")
_Analysis = Literal["summary", "history", "baseline", "cohort", "trend", "shifts"]


class SurveyArgs(MetricArg):
    analyses: list[_Analysis] = Field(
        default=["summary", "baseline", "cohort", "trend"],
        description="summary = the 28-day window (n, mean, median, min and max day); history = the same for the days "
                    "before it; baseline = window vs history (difference, % change, Cohen's d); cohort = population "
                    "percentile of the window mean; trend = weekly means, slope, trend test and fits over the window; "
                    "shifts = dates where the window mean shifts.")


class RelationshipArgs(BaseModel):
    metrics: list[str] | None = Field(default=None, description="Two metrics for one pair at lags 0-3, or several "
                                                                "for every same-day pair; omit for all recorded metrics.")
    period: Literal["window", "history"] = _RELATION_PERIOD


class LevelArgs(BaseModel):
    metrics: list[str] = Field(default_factory=list, description="Metric ids to measure; empty = only the "
                                                                 "profile and the blood panel.")
    period: _PERIODS = Field(default="window", description="Period measured (window = most recent 28 days).")
    compare_to: _PERIODS | None = Field(default=None, description="Optional period to compare against.")


class SurveyDeviationArgs(MetricArg):
    reference: _PERIODS = Field(description="Period whose values define the usual level.")
    center: Literal["median", "mean"] = Field(description="Center of the band.")
    spread: Literal["nmad", "sd"] = Field(description="Spread unit of the band (normalized MAD or standard deviation).")
    k: float = Field(gt=0, description="Band half-width in spread units.")
    evaluate: Literal["window", "first_half", "second_half", "last_7", "prior_21"] = Field(
        default="window", description="Part of the window whose days are checked against the band.")


class SurveyRelationArgs(BaseModel):
    metrics: list[str] | None = Field(default=None, description="Two metrics for one pair, or several for every "
                                                                "pair among them; omit for all recorded metrics.")
    max_lag: int = Field(default=0, ge=0, le=3, description="Also test leads/lags up to this many days (0 = same day).")
    period: Literal["window", "history"] = _RELATION_PERIOD
    top: int = Field(default=15, ge=1, le=100, description="With several metrics: pairs returned, largest |r| first.")
    groups: list[list[str]] | None = Field(default=None, description="Instead: groups of 3+ metrics, each with its "
                                           "same-day pairs and their mean and smallest |r|.")


class PythonArgs(BaseModel):
    code: str = Field(description="Python 3 source. The user's daily data is in data.json in the working "
                                  "directory: {metric: {\"YYYY-MM-DD\": value}} plus profile, blood, cohort, window.")
    timeout_seconds: float = Field(default=60, gt=0, le=300)


def _lag_words(a: str, b: str, lag: int) -> str:
    """correlation_table pairs a[t] with b[t+lag]."""
    if lag == 0:
        return "same day"
    lead, follow = (a, b) if lag > 0 else (b, a)
    return f"{lead} leads {follow} by {abs(lag)} day{'s' if abs(lag) > 1 else ''}"


def _p_value(r: float | None, n: int) -> float | None:
    """Two-sided p for a Spearman r (Fisher z, normal approximation)."""
    if r is None or n < 4 or abs(r) >= 1:
        return None if r is None or n < 4 else 0.0
    return round(2 * (1 - NormalDist().cdf(abs(math.atanh(r)) * math.sqrt(n - 3))), 4)


def survey_level(b: WearableBundle, metrics: list[str], period: str, compare_to: str | None) -> dict:
    out: dict[str, Any] = {"profile": b.profile or None}
    if b.blood:
        out["blood"] = an.blood_derived(b)
    rows = []
    for m in metrics:
        vals = an._period(b, m, period)
        row: dict[str, Any] = {"metric": m, "unit": an._unit(m), "period": period, "n": len(vals)}
        if vals:
            row.update(mean=an._r(statistics.fmean(vals)), median=an._r(statistics.median(vals)),
                       sd=an._r(statistics.stdev(vals)) if len(vals) > 1 else None,
                       min=an._r(min(vals)), max=an._r(max(vals)))
        if compare_to:
            row["vs_" + compare_to] = _numbers_only(an.compare_periods(b, m, period, compare_to), "cohens_d",
                                                    ("effect_size",))
        cohort = an.cohort_position(b, m)
        row["cohort"] = (_numbers_only(cohort, "percentile", ("tertile", "near_boundary"))
                         if cohort.get("label") != "no_cohort_reference" else "no cohort reference for this metric")
        rows.append(row)
    out["metrics"] = rows
    return out


def survey_shape(b: WearableBundle, m: str) -> dict:
    out = an.trajectory_profile(b, m)
    shifts = an.change_point(b, m)
    out["level_segments"] = shifts.get("segments", shifts)
    out["daily_values"] = {str(d): v for d, v in b.window(m)}
    return out


def survey_deviations(b: WearableBundle, m: str, reference: str, center: str, spread: str, k: float,
                      evaluate: str) -> dict:
    out = an.deviation_runs(b, m, reference, center, spread, k, evaluate)
    for run in out.get("runs", []):   # the benchmark-tuned "settled" rule is not part of the survey tool
        run.pop("settled_on", None)
        run.pop("days_peak_to_settled", None)
    return out


def survey_relationships(b: WearableBundle, metrics: list[str], max_lag: int, period: str, top: int,
                         groups: list[list[str]] | None) -> dict:
    if groups:
        return an.pairwise_correlations(b, metrics, period, 0, groups)

    def pair(ma: str, mb: str) -> dict:
        lags = {int(k): v for k, v in an.correlation_table(b, ma, mb, max_lag, period)["by_lag"].items()}
        rows = [{"timing": _lag_words(ma, mb, k), "r": v.get("r"), "n": v.get("n"),
                 "p": _p_value(v.get("r"), v.get("n") or 0)} for k, v in sorted(lags.items(), key=lambda kv: abs(kv[0]))]
        best = max(rows, key=lambda x: abs(x["r"] or 0))
        return {"pair": [ma, mb], "same_day": rows[0], "strongest": best, **({"by_timing": rows} if max_lag else {})}

    if len(metrics) == 2:
        return {**pair(*metrics), "period": period, "method": "Spearman rank correlation; p from Fisher z"}
    rows = [pair(ma, mb) for ma, mb in combinations(metrics, 2)]
    for row in rows:
        row.pop("by_timing", None)
    rows.sort(key=lambda x: -abs(x["strongest"]["r"] or 0))
    return {"pairs": rows[:top], "pairs_not_shown": len(rows) - min(top, len(rows)), "period": period,
            "max_lag": max_lag, "method": "Spearman rank correlation per pair, sorted by the largest |r| over "
                                          "the tested timings; p from Fisher z (not corrected for multiple pairs)"}


def create_wearable_tools(
    bundle: WearableBundle | None,
    names: Collection[str],
    metrics: Collection[str] = ALL_METRICS,
    *,
    fs: Any = None,
    shell: Any = None,
    work_dir: Path | None = None,
    cache: dict[str, str] | None = None,
) -> list[ToolDefinition]:
    """ToolDefinitions for `names`, refusing metrics outside `metrics`. `cache` (one dict per question, shared by
    every agent of the run) returns a repeated read-only call's earlier result instead of computing it again."""
    unknown = sorted(set(names) - set(WEARABLE_TOOLS))
    if unknown:
        raise ValueError(f"unknown wearable tools {unknown}")
    allowed = tuple(metrics)

    def data() -> WearableBundle:
        if bundle is None:
            raise ValueError("no structured wearable data was found in this input")
        return bundle

    def metric(name: str) -> str:
        m = resolve_metric(name)
        if m not in allowed:
            raise ValueError(f"metric {m!r} is outside this agent's permitted metrics {list(allowed)}; "
                             "report it as missing so the delegating agent can route it")
        return m

    def many(names_: list[str] | None) -> list[str]:
        return [metric(n) for n in names_] if names_ else [m for m in allowed if data().values.get(m)]

    def positions(a: PositionArgs) -> dict:
        names = ([a.metric] if a.metric else []) + list(a.metrics or [])
        if not names:
            raise ValueError("give `metric` or `metrics`")
        found = [_numbers_only(an.cohort_position(data(), metric(n), a.stat), "percentile", ("tertile", "near_boundary"))
                 for n in names]
        return found[0] if len(found) == 1 else {"positions": found}


    def survey(a: SurveyArgs) -> dict:
        b, m = data(), metric(a.metric)
        series = b.values.get(m) or {}
        before = b.window_start - timedelta(days=1)
        actions = {
            "summary": lambda: an.query_metric(b, m, b.window_start, b.end),
            "history": lambda: an.query_metric(b, m, min(series), before) if series and min(series) <= before
            else {"metric": m, "note": "no records before the window"},
            "baseline": lambda: _numbers_only(an.compare_periods(b, m, "window", "history"), "cohens_d",
                                              ("effect_size",)),
            "cohort": lambda: _numbers_only(an.cohort_position(b, m), "percentile", ("tertile", "near_boundary")),
            "trend": lambda: an.trajectory_profile(b, m),
            "shifts": lambda: an.change_point(b, m),
        }
        out: dict[str, Any] = {"metric": m}
        for name in dict.fromkeys(a.analyses):
            try:
                out[name] = actions[name]()
            except Exception as error:  # noqa: BLE001 - one part failing does not void the others
                out[name] = {"error": str(error)}
        return out

    def relationship(a: RelationshipArgs) -> dict:
        chosen = many(a.metrics)
        if a.metrics and len(chosen) == 2:
            return an.correlation_table(data(), chosen[0], chosen[1], 3, a.period)
        return an.pairwise_correlations(data(), chosen, a.period)

    async def run_python(a: PythonArgs) -> dict:
        if fs is None or shell is None or work_dir is None:
            raise ValueError("code execution is not available in this context")
        b = data()
        payload = {"profile": b.profile, "blood": b.blood, "cohort": b.cohort,
                   "window": [str(b.window_start), str(b.end)],
                   **{m: {str(d): v for d, v in sorted(series.items())} for m, series in b.values.items()}}
        fs.write_text(str(work_dir / "data.json"), json.dumps(payload))
        script = work_dir / "script.py"
        fs.write_text(str(script), a.code)
        # The interpreter running the harness, unless DSH_PYTHON_DIR puts another one first on PATH: a bare
        # "python" may not exist (on Windows it can be the Microsoft Store alias, exit 9009).
        exe = "python" if os.environ.get("DSH_PYTHON_DIR") else f'"{sys.executable}"'
        res = await shell.run(ShellExecRequest(command=f'{exe} "{script}"', workdir=str(work_dir),
                                               timeout_seconds=a.timeout_seconds))
        return {"exit_code": res.exit_code, "stdout": res.stdout[-8000:], "stderr": res.stderr[-4000:],
                "timed_out": res.timed_out}

    specs: dict[str, tuple[str, type[BaseModel], Callable[[Any], Any]]] = {
        # A. data access and quality
        "query_metric": ("Read one metric over any date range, window or history included: daily values, a "
                         "summary, or one aggregate (mean, median, sum, min/max with date, days above or below a "
                         "threshold), optionally per week or month, with days recorded. Use when you need a "
                         "metric's values or level over a period.",
                         QueryArgs, lambda a: an.query_metric(data(), metric(a.metric), a.start_date, a.end_date,
                                                              a.operation, a.comparator, a.threshold, a.group_by)),
        # B. descriptive statistics
        "cohort_position": ("Where the user sits in the population for one or several metrics: the cohort "
                             "percentile of each window mean/median. Use when the question asks how the user compares "
                             "with the population.",
                            PositionArgs, lambda a: positions(a)),
        "compare_periods": ("Difference, % change and effect size (Cohen's d) of a metric between two periods. Use when "
                            "comparing named periods such as first_half, second_half, last_7 or prior_21.",
                            PeriodArgs, lambda a: _numbers_only(an.compare_periods(data(), metric(a.metric), a.period_a,
                                                                                    a.period_b), "cohens_d", ("effect_size",))),
        "compare_ranges": ("A metric's level in one explicit date range against another: mean and median of each "
                           "(with days recorded), their difference and % change. Use when both comparison intervals are "
                           "given as explicit calendar dates.",
                           CompareRangesArgs, lambda a: an.compare_ranges(data(), metric(a.metric),
                                                                          (a.start_date, a.end_date),
                                                                          (a.base_start_date, a.base_end_date))),
        "trend_range": ("How a metric moved over an explicit date range: % change between its first and last "
                        "quarter and first and last 30 days (means and medians) and along a fitted line, plus "
                        "monthly means and medians. Use when movement over an explicit date range is the main question.",
                        RangeArgs, lambda a: an.trend_range(data(), metric(a.metric), a.start_date, a.end_date)),
        # C. trends and temporal dynamics
        "deviation_runs": ("Days outside a band (center +- k x spread of a reference period you choose), grouped "
                           "into runs with each run's peak, first day back inside, and settled day (two days in a "
                           "row within 1 spread; null = never). Use when counting or describing episodes away from "
                           "a usual level, or how fast one settled.",
                           DeviationArgs, lambda a: an.deviation_runs(data(), metric(a.metric), a.reference, a.center,
                                                                      a.spread, a.k, a.evaluate)),
        "trajectory_profile": ("A metric's course over the 28-day window in numbers: weekly means, robust slope, "
                               "trend test, linear and quadratic fits (R2, curvature, turning day), highest and "
                               "lowest days. Use when the question is about the shape or direction of that course.",
                               MetricArg, lambda a: an.trajectory_profile(data(), metric(a.metric))),
        "blood_derived": ("The supplied blood panel with indices computed from it: HOMA-IR, TG/HDL ratio and "
                          "non-HDL cholesterol, as numbers without cut-offs. Use when a conclusion depends on "
                          "insulin resistance or the lipid profile.",
                          NoArgs, lambda a: an.blood_derived(data())),
        "change_point": ("Dates where a metric's window mean shifts, with the dates and mean of each segment "
                         "(binary segmentation). Use when the question is about when or how the level changed within "
                         "the window.",
                         MetricArg, lambda a: an.change_point(data(), metric(a.metric))),
        # relationships: numbers only, no fitted label
        "correlation_table": ("Raw Spearman coefficients and overlap counts for a named pair at every requested lag. "
                              "Does not select a best lag or classify strength/direction. Use when exactly two named "
                              "signals and their same-day or lead-lag relationship must be examined.",
                              RelationArgs, lambda a: an.correlation_table(
                                  data(), metric(a.metric_a), metric(a.metric_b), a.max_lag, a.period)),
        "pairwise_correlations": ("Raw Spearman coefficient and overlap count for every requested metric pair, "
                                  "same day and optionally at each lead/lag; or, for given groups of metrics, each "
                                  "group's pairs with mean and smallest |r|. No ranking. Use when several candidate "
                                  "pairs or groups must be compared.",
                                  PairwiseArgs, lambda a: an.pairwise_correlations(
                                      data(), many(a.metrics), a.period, a.max_lag,
                                      [many(g) for g in a.groups or []])),
        # L. one-call surveys
        "analyze_metric": ("Survey one metric in a single call: any of its window summary, history, baseline "
                           "comparison, cohort percentile, trend and level shifts (default: summary, baseline, cohort, "
                           "trend). Use when you first look at a metric, before deciding what else to measure.",
                           SurveyArgs, survey),
        "analyze_relationship": ("Spearman coefficients with overlap counts: one pair at lags 0-3, or every same-day "
                                 "pair of several metrics. No ranking or labels. Use when you need to see how signals move "
                                 "together.",
                                 RelationshipArgs, relationship),
        "run_python": ("Run Python code in your sandboxed work directory against data.json. Use when multi-step "
                       "arithmetic, robust statistics, counts, or transformations over daily values are required and "
                       "a standard read-only tool does not return the result; do not calculate long lists mentally.",
                       PythonArgs, run_python),
        # S. survey tools (the survey-tool lead): level, shape, deviations, relationships
        "survey_level": ("Where metrics sit: n, mean, median, sd, min and max over a period, optionally the "
                         "difference from another period, and the population percentile where a cohort reference "
                         "exists; always the profile and the blood panel with its derived indices. Use to see how "
                         "high or low a signal is.",
                         LevelArgs, lambda a: survey_level(data(), [metric(m) for m in a.metrics], a.period,
                                                           a.compare_to)),
        "survey_shape": ("How one metric moved over the 28-day window: its daily values, weekly means, robust "
                         "slope and trend test, linear and quadratic fits (curvature, turning day), level segments, "
                         "highest and lowest days. Naming the shape is left to you.",
                         MetricArg, lambda a: survey_shape(data(), metric(a.metric))),
        "survey_deviations": ("Days outside a band you define (center +- k x spread of a reference period), grouped "
                              "into consecutive runs with each run's peak and the first later day back inside. Use "
                              "for days or episodes away from a usual level.",
                              SurveyDeviationArgs, lambda a: survey_deviations(
                                  data(), metric(a.metric), a.reference, a.center, a.spread, a.k, a.evaluate)),
        "survey_relationships": ("Spearman correlations: for two metrics, every timing up to max_lag days in both "
                                 "directions; for several, every pair sorted by |r|; for groups, each group's "
                                 "same-day pairs. Each r comes with its overlap n and p. No strength labels.",
                                 SurveyRelationArgs, lambda a: survey_relationships(
                                     data(), many(a.metrics), a.max_lag, a.period, a.top,
                                     [many(g) for g in a.groups] if a.groups else None)),
    }

    def check_metrics(args: BaseModel) -> None:
        """Refuse a metric outside this agent's scope before the cache is read: a result another agent computed
        must not reach an agent that may not read that metric."""
        for field_name in ("metric", "metric_a", "metric_b"):
            if isinstance(value := getattr(args, field_name, None), str):
                metric(value)
        for value in (getattr(args, "metrics", None) or []):
            metric(value)
        for group in (getattr(args, "groups", None) or []):
            for value in group:
                metric(value)

    tools = []
    for name in names:
        description, params, fn = specs[name]

        def execute_sync(args: BaseModel, ctx: ToolRunContext, fn=fn, name=name) -> str:
            if cache is None:
                return json.dumps(fn(args), ensure_ascii=False, default=str)
            check_metrics(args)
            key = name + ":" + args.model_dump_json()
            if key not in cache:
                cache[key] = json.dumps(fn(args), ensure_ascii=False, default=str)
            return cache[key]

        async def execute_async(args: BaseModel, ctx: ToolRunContext, fn=fn) -> str:
            result = fn(args)
            if hasattr(result, "__await__"):
                result = await result
            return json.dumps(result, ensure_ascii=False, default=str)

        # All analysis functions are synchronous. Dispatching them via a
        # bounded thread pool lets independent read-only calls from one model
        # step overlap without blocking the agent event loop. ``run_python``
        # already awaits the sandboxed subprocess and therefore stays native
        # async. Side-effecting tools remain exclusive regardless of execution
        # kind, preserving the scheduler's barrier semantics.
        is_async = name == "run_python"
        timeout_seconds = 300 if is_async else 10

        tools.append(define_tool(
            name,
            description,
            params,
            execute_async if is_async else execute_sync,
            is_concurrency_safe=name != "run_python",
            execution_kind="async" if is_async else "thread",
            timeout_seconds=timeout_seconds,
        ))
    return tools
