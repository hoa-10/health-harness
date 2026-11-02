
from __future__ import annotations

import json
import os
import sys
from datetime import date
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
    "A": ("get_window", "get_history", "query_metric", "data_coverage"),
    "B": ("summarize", "cohort_position", "baseline_compare", "compare_periods", "compare_ranges", "trend_range"),
    "C": ("excursion_count", "trend_shape", "anomaly_episode", "recovery_time", "change_point"),
    "D": ("lagged_correlation", "rank_pairs", "rank_triplets", "concordance", "proxy_trajectory"),
    "E": ("blood_panel_assess", "phenotype_classify", "fitness_profile", "recommendation_policy"),
    "F": ("option_screen", "match_label_to_option", "make_chart", "run_python"),
    "G": ("correlation_table", "pairwise_correlations"),
    "H": ("deviation_runs", "trajectory_profile"),
    "I": ("blood_derived",),
}
WEARABLE_TOOLS: tuple[str, ...] = tuple(t for names in GROUPS.values() for t in names)
ALL_METRICS: tuple[str, ...] = tuple(METRICS)

# every agent's input lists the metric ids once (its data profile); schemas are resent with every call
_METRIC = "Metric id from the data profile in the input (a display name also works)."
_PERIODS = Literal["window", "first_half", "second_half", "last_7", "prior_21", "history", "previous_28"]


class NoArgs(BaseModel):
    pass


class MetricArg(BaseModel):
    metric: str = Field(description=_METRIC)


class HistoryArgs(MetricArg):
    last_days: int = Field(default=0, ge=0, le=60, description="Also return the last N history days (0 = summary only).")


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


class SummarizeArgs(MetricArg):
    scope: Literal["window", "history"] = "window"


class PositionArgs(BaseModel):
    metric: str | None = Field(default=None, description=_METRIC)
    metrics: list[str] | None = Field(default=None, description="Several metrics at once, instead of `metric`.")
    stat: Literal["mean", "median"] = "mean"


class PeriodArgs(MetricArg):
    period_a: _PERIODS = Field(description="Period of interest (window = most recent 28 days; halves are of the window).")
    period_b: _PERIODS = Field(description="Baseline period.")


class ThresholdArgs(MetricArg):
    k: float = Field(default=1.5, gt=0, description="Deviation threshold in nMAD units.")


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


class RankArgs(MetricsArg):
    top: int = Field(default=5, ge=1, le=20)


class ProxyArgs(BaseModel):
    target: str = Field(description="Metric whose trajectory to reconstruct. " + _METRIC)
    proxies: list[str] | None = Field(default=None, description="Predictor metrics; omit to pick related ones.")


class LabelArgs(BaseModel):
    label: str = Field(description="A tool result label or description to match against the answer options.")


class ChartArgs(BaseModel):
    metrics: list[str] = Field(description="1-4 metrics to plot over the window. " + _METRIC)
    name: str = Field(default="chart", pattern=r"^[a-z0-9_]{1,40}$", description="File name stem (snake_case).")


class PythonArgs(BaseModel):
    code: str = Field(description="Python 3 source. The user's daily data is in data.json in the working "
                                  "directory: {metric: {\"YYYY-MM-DD\": value}} plus profile, blood, cohort, window.")
    timeout_seconds: float = Field(default=60, gt=0, le=300)


def create_wearable_tools(
    bundle: WearableBundle | None,
    names: Collection[str],
    metrics: Collection[str] = ALL_METRICS,
    *,
    fs: Any = None,
    shell: Any = None,
    work_dir: Path | None = None,
) -> list[ToolDefinition]:
    """ToolDefinitions for `names`, refusing metrics outside `metrics`."""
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

    def make_chart(a: ChartArgs) -> dict:
        if fs is None or work_dir is None:
            raise ValueError("charts are not available in this context")
        path = work_dir / f"{a.name}.svg"
        fs.write_text(str(path), an.svg_chart(data(), [metric(m) for m in a.metrics]))
        return {"path": str(path), "format": "svg"}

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
        "get_window": ("Daily values of one metric over the most recent 28-day window (null = not recorded). "
                       "Use when individual days or the shape inside that fixed window matter.",
                       MetricArg, lambda a: an.get_window(data(), metric(a.metric))),
        "get_history": ("Summary of a metric's history before the window (n, mean, median, nMAD), "
                        "optionally with its last N days. Use when comparing the current window with the user's "
                        "personal baseline.",
                        HistoryArgs, lambda a: an.get_history(data(), metric(a.metric), a.last_days)),
        "query_metric": ("Read one metric over any date range, window or history included: daily values, a "
                         "summary, or one aggregate (mean, median, sum, min/max with date, days above or below a "
                         "threshold), optionally per week or month, with days recorded. Use when you need a "
                         "metric's values or level over a period.",
                         QueryArgs, lambda a: an.query_metric(data(), metric(a.metric), a.start_date, a.end_date,
                                                              a.operation, a.comparator, a.threshold, a.group_by)),
        "data_coverage": ("Valid days, longest gap, continuity and availability per metric in the window. "
                          "Use when gaps or cross-metric overlap could affect confidence.",
                          MetricsArg, lambda a: an.data_coverage(data(), many(a.metrics))),
        # B. descriptive statistics
        "summarize": ("Mean, median, min, max, std and n of a metric over the window or the history. Use when one "
                      "overall level or distribution is enough.",
                      SummarizeArgs, lambda a: an.summarize(data(), metric(a.metric), a.scope)),
        "cohort_position": ("Where the user sits in the population for one or several metrics: the cohort "
                             "percentile of each window mean/median. Use when the question asks how the user compares "
                             "with the population.",
                            PositionArgs, lambda a: positions(a)),
        "baseline_compare": ("How the window compares with the user's own usual level: window and history medians, "
                              "robust z-score and % change. Use when comparing the current 28-day window with the "
                              "user's own history.",
                             MetricArg, lambda a: _numbers_only(an.baseline_compare(data(), metric(a.metric)),
                                                                 "robust_z", ("label",))),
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
        "excursion_count": ("How often the metric left its normal band in the window: days in the second half beyond "
                             "k x nMAD from the first-half median, with a frequency label.",
                            ThresholdArgs, lambda a: an.excursion_count(data(), metric(a.metric), a.k)),
        "trend_shape": ("The shape of the trajectory over the window as one of ten labels (up, down, flat, hump, dip, "
                        "swings, level-off ...), from Theil-Sen, Mann-Kendall and a two-segment fit.", MetricArg, lambda a: an.trend_shape(data(), metric(a.metric))),
        "anomaly_episode": ("Anomalies against the user's usual range from history: how many sustained multi-day "
                            "episodes, single-day spikes, drift or constant, as one label.",
                            MetricArg, lambda a: an.anomaly_episode(data(), metric(a.metric))),
        "recovery_time": ("How fast the metric recovered from its largest multi-day deviation in the window, with a "
                          "speed label (rapid / moderate / slow / no recovery).",
                          ThresholdArgs, lambda a: an.recovery_time(data(), metric(a.metric), a.k)),
        "deviation_runs": ("Days outside a band (center +- k x spread of a reference period you choose), grouped "
                           "into runs of consecutive days with each run's peak and the first later day back inside. "
                           "Use when counting or describing days or episodes away from a usual level, or how fast "
                           "one settled.",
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
        # D. cross-signal relationships
        "lagged_correlation": ("Spearman correlation of two metrics at lags -k..+k over the window, with the "
                               "strongest lag and a strength/direction label.",
                               LagArgs, lambda a: an.lagged_correlation(data(), metric(a.metric_a), metric(a.metric_b), a.max_lag)),
        "rank_pairs": ("Metric pairs ranked by their strongest lagged Spearman correlation.",
                       RankArgs, lambda a: an.rank_pairs(data(), many(a.metrics), top=a.top)),
        "rank_triplets": ("Metric triplets ranked by how consistently they move together on the same day.",
                          RankArgs, lambda a: an.rank_triplets(data(), many(a.metrics), top=a.top)),
        "concordance": ("Whether two signals point the same way: each placed favourable / middle / unfavourable "
                        "(cohort tertiles or cut-offs), then one combined label (concordant / discordant / intermediate).",
                        PairArgs, lambda a: an.concordance(data(), metric(a.metric_a), metric(a.metric_b))),
        "proxy_trajectory": ("Estimate the window trajectory of a metric that has no window values, from metrics it "
                             "moved with in the user's history; returns the expected shape as a label.",
                             ProxyArgs, lambda a: an.proxy_trajectory(data(), metric(a.target),
                                                                      [metric(p) for p in a.proxies] if a.proxies else None)),
        # G. benchmark-neutral relationships: numbers only, no fitted label or option mapping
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
        # E. health inference
        "blood_panel_assess": ("Each blood marker flagged against clinical cut-offs, plus derived HOMA-IR, TG/HDL and "
                               "non-HDL.",
                               NoArgs, lambda a: an.blood_panel_assess(data())),
        "phenotype_classify": ("The combined health phenotype, by a fixed rule: the wearable fitness level "
                               "(fitness_profile) crossed with the metabolic blood status gives one phenotype label, plus "
                               "the differential candidates ranked most likely first.", NoArgs, lambda a: an.phenotype_classify(data())),
        "fitness_profile": ("The user's wearable fitness/activity level (favourable / intermediate / unfavourable), by a "
                            "fixed rule: resting heart rate decides when outside the population's middle third, else "
                            "daily steps; METs and VO2max are reported alongside. Without wearable records but with a "
                            "blood panel, gives the pattern the metabolic profile is expected to go with.",
                            NoArgs, lambda a: an.fitness_profile(data())),
        "recommendation_policy": ("The recommended next step by a fixed policy (refer for red flags, else reinforce, "
                                  "initiate a program or maintain), with the reasons it rests on.",
                                  NoArgs, lambda a: an.recommendation_policy(data())),
        # F. support and output
        "option_screen": ("Flag answer options that break answer constraints (implausible values, emergency "
                          "escalation, BMI-only, single-day, prescriptions, ...).", NoArgs, lambda a: an.option_screen(data())),
        "match_label_to_option": ("Rank the answer options A-J by overlap with a tool label or description.",
                                  LabelArgs, lambda a: an.match_label_to_option(data(), a.label)),
        "make_chart": ("Draw an SVG line chart of 1-4 metrics over the window into your work directory. Use when a "
                       "visual artifact is requested or materially clarifies several daily series.",
                       ChartArgs, make_chart),
        "run_python": ("Run Python code in your sandboxed work directory against data.json. Use when multi-step "
                       "arithmetic, robust statistics, counts, or transformations over daily values are required and "
                       "a standard read-only tool does not return the result; do not calculate long lists mentally.",
                       PythonArgs, run_python),
    }

    tools = []
    for name in names:
        description, params, fn = specs[name]

        def execute_sync(args: BaseModel, ctx: ToolRunContext, fn=fn) -> str:
            result = fn(args)
            return json.dumps(result, ensure_ascii=False, default=str)

        async def execute_async(args: BaseModel, ctx: ToolRunContext, fn=fn) -> str:
            result = fn(args)
            if hasattr(result, "__await__"):
                result = await result
            return json.dumps(result, ensure_ascii=False, default=str)

        # All analysis/chart functions are synchronous. Dispatching them via a
        # bounded thread pool lets independent read-only calls from one model
        # step overlap without blocking the agent event loop. ``run_python``
        # already awaits the sandboxed subprocess and therefore stays native
        # async. Side-effecting tools remain exclusive regardless of execution
        # kind, preserving the scheduler's barrier semantics.
        is_async = name == "run_python"
        timeout_seconds = 300 if is_async else (30 if name == "make_chart" else 10)

        tools.append(define_tool(
            name,
            description,
            params,
            execute_async if is_async else execute_sync,
            is_concurrency_safe=name not in ("make_chart", "run_python"),
            execution_kind="async" if is_async else "thread",
            timeout_seconds=timeout_seconds,
        ))
    return tools
