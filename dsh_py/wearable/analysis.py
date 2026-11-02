"""One pure function per wearable tool. Each takes the parsed bundle and resolved
metric ids and returns a plain dict: the computed numbers, the method, and a
`label` / `description` in the dataset's own vocabulary so the answering agent
can match it to an option. Labels are computed evidence, not the final answer.
"""

from __future__ import annotations

import re
import statistics
from datetime import date, timedelta
from itertools import combinations
from typing import Any, Sequence

from dsh_py.wearable import knowledge as kb
from dsh_py.wearable import stats
from dsh_py.wearable.data import METRICS, WINDOW_DAYS, WearableBundle

MIN_VALID = 14          # valid window days needed for shape/trend/recovery questions


def _r(x: float | None, nd: int = 2) -> float | None:
    return None if x is None else round(x, nd)


def _unit(m: str) -> str:
    return METRICS[m].unit


def _insufficient(m: str, n: int, need: int) -> dict[str, Any]:
    if n == 0:
        return {"metric": m, "n_valid": 0, "label": "not_recorded",
                "description": f"{m} has no records in the window, so it cannot be measured: do not retry other "
                               "tools on it; estimate it from linked metrics with proxy_trajectory, or report it "
                               "as missing"}
    return {"metric": m, "n_valid": n, "label": "insufficient_data",
            "description": f"too few valid {m} readings in the window ({n} of {WINDOW_DAYS}, need {need})"}


# --- A. data access and quality --------------------------------------------

def get_window(b: WearableBundle, m: str) -> dict[str, Any]:
    days = b.window(m)
    return {"metric": m, "unit": _unit(m), "window": [str(b.window_start), str(b.end)],
            "days": [{"date": str(d), "value": v} for d, v in days],
            "n_valid": sum(v is not None for _, v in days)}


def history_summary(b: WearableBundle, m: str) -> dict[str, Any]:
    h = b.history(m)
    if not h:
        return {"metric": m, "n": 0, "note": "no history before the window"}
    xs = [v for _, v in h]
    return {"metric": m, "unit": _unit(m), "n": len(xs), "first": str(h[0][0]), "last": str(h[-1][0]),
            "mean": _r(statistics.fmean(xs)), "median": _r(stats.median(xs)), "nmad": _r(stats.nmad(xs))}


def get_history(b: WearableBundle, m: str, last_days: int = 0) -> dict[str, Any]:
    out = history_summary(b, m)
    if last_days > 0:
        out["recent_days"] = [{"date": str(d), "value": v} for d, v in b.history(m)[-last_days:]]
    return out


_COMPARE = {"<": lambda a, t: a < t, "<=": lambda a, t: a <= t, ">": lambda a, t: a > t, ">=": lambda a, t: a >= t}
_VALUES_CAP = 92   # daily values are listed for ranges up to about a quarter


def _aggregate(days: list[tuple[date, float]], operation: str, comparator: str, threshold: float | None) -> Any:
    xs = [v for _, v in days]
    if operation == "summary":
        lo, hi = min(days, key=lambda d: d[1]), max(days, key=lambda d: d[1])
        return {"n": len(xs), "mean": _r(statistics.fmean(xs)), "median": _r(stats.median(xs)),
                "min": {"date": str(lo[0]), "value": lo[1]}, "max": {"date": str(hi[0]), "value": hi[1]}}
    if operation in ("mean", "median", "sum"):
        return _r({"mean": statistics.fmean, "median": stats.median, "sum": sum}[operation](xs))
    if operation in ("min", "max"):
        d, v = (min if operation == "min" else max)(days, key=lambda d: d[1])
        return {"date": str(d), "value": v}
    if operation == "count":
        if comparator not in _COMPARE or threshold is None:
            raise ValueError("count needs a comparator (<, <=, >, >=) and a threshold")
        return sum(_COMPARE[comparator](v, threshold) for v in xs)
    raise ValueError(f"unknown operation {operation!r}")


def query_metric(b: WearableBundle, m: str, start: date, end: date, operation: str = "summary",
                 comparator: str = "", threshold: float | None = None, group_by: str = "none") -> dict[str, Any]:
    """One metric over an explicit inclusive date range: its daily values or one aggregate,
    optionally per calendar month or ISO week. Days without a record are skipped and counted."""
    if start > end:
        raise ValueError("start_date is after end_date")
    series = b.values.get(m, {})
    days = sorted((d, v) for d, v in series.items() if start <= d <= end)
    n_days = (end - start).days + 1
    out: dict[str, Any] = {"metric": m, "unit": _unit(m), "range": [str(start), str(end)],
                           "days_in_range": n_days, "days_recorded": len(days)}
    if b.end is not None and end > b.end:
        out["note"] = f"no records after {b.end}"
    if not days:
        return {**out, "result": None, "note": "no records for this metric in the range"}
    if operation == "values":
        if n_days > _VALUES_CAP:
            raise ValueError(f"values lists at most {_VALUES_CAP} days; use an aggregate or group_by for longer ranges")
        return {**out, "days": [{"date": str(d), "value": v} for d, v in days]}
    if group_by == "none":
        return {**out, "operation": operation, "result": _aggregate(days, operation, comparator, threshold)}
    if group_by not in ("month", "week"):
        raise ValueError("group_by must be none, month or week")
    groups: dict[str, list[tuple[date, float]]] = {}
    for d, v in days:
        key = f"{d:%Y-%m}" if group_by == "month" else f"{d.isocalendar().year}-W{d.isocalendar().week:02d}"
        groups.setdefault(key, []).append((d, v))
    return {**out, "operation": operation, "group_by": group_by,
            "groups": [{"period": k, "days_recorded": len(g), "result": _aggregate(g, operation, comparator, threshold)}
                       for k, g in groups.items()]}


def _range_days(b: WearableBundle, m: str, start: date, end: date) -> list[tuple[date, float]]:
    if start > end:
        raise ValueError("a range starts after it ends")
    return sorted((d, v) for d, v in b.values.get(m, {}).items() if start <= d <= end)


def _pct(new: float, old: float) -> float | None:
    return _r(100 * (new - old) / abs(old)) if old else None


def compare_ranges(b: WearableBundle, m: str, a: tuple[date, date], base: tuple[date, date]) -> dict[str, Any]:
    """A metric's level in range `a` against range `base`: mean and median of each, their difference and % change."""
    out: dict[str, Any] = {"metric": m, "unit": _unit(m)}
    raw = {}
    for name, (s, e) in (("range", a), ("base", base)):
        xs = [v for _, v in _range_days(b, m, s, e)]
        raw[name] = {"mean": statistics.fmean(xs), "median": stats.median(xs)} if xs else None
        out[name] = {"dates": [str(s), str(e)], "days_in_range": (e - s).days + 1, "days_recorded": len(xs),
                     **({k: _r(v) for k, v in raw[name].items()} if xs else {"mean": None, "median": None})}
    if not (raw["range"] and raw["base"]):
        return {**out, "note": "a range has no records for this metric"}
    for k in ("mean", "median"):   # from the unrounded values
        out[f"{k}_difference"] = _r(raw["range"][k] - raw["base"][k])
        out[f"{k}_pct_change"] = _pct(raw["range"][k], raw["base"][k])
    return out


def trend_range(b: WearableBundle, m: str, start: date, end: date) -> dict[str, Any]:
    """How a metric moved over an explicit range: % change between its first and last quarter (means and
    medians), between its first and last 30 days, and along a fitted straight line; plus monthly means."""
    days = _range_days(b, m, start, end)
    n = (end - start).days + 1
    out: dict[str, Any] = {"metric": m, "unit": _unit(m), "range": [str(start), str(end)],
                           "days_in_range": n, "days_recorded": len(days)}
    if len(days) < 8:
        return {**out, "note": "too few records in the range for a trend"}

    def part(lo: date, hi: date) -> list[float]:
        return [v for d, v in days if lo <= d <= hi]

    q = timedelta(days=n // 4)
    first_q, last_q = part(start, start + q - timedelta(days=1)), part(end - q + timedelta(days=1), end)
    first_30, last_30 = part(start, start + timedelta(days=29)), part(end - timedelta(days=29), end)
    changes = {}
    for label, xs, ys in (("first_vs_last_quarter", first_q, last_q), ("first_vs_last_30_days", first_30, last_30)):
        if xs and ys:
            changes[label] = {"mean_pct": _pct(statistics.fmean(ys), statistics.fmean(xs)),
                              "median_pct": _pct(stats.median(ys), stats.median(xs))}
    xs_, ys_ = [float((d - start).days) for d, _ in days], [v for _, v in days]
    mx, my = statistics.fmean(xs_), statistics.fmean(ys_)   # least-squares line
    slope = sum((x - mx) * (y - my) for x, y in zip(xs_, ys_)) / (sum((x - mx) ** 2 for x in xs_) or 1)
    icpt = my - slope * mx
    changes["fitted_line_pct"] = _pct(icpt + slope * (n - 1), icpt)
    monthly: dict[str, list[float]] = {}
    for d, v in days:
        monthly.setdefault(f"{d:%Y-%m}", []).append(v)
    return {**out, "change": changes,
            "monthly": [{"month": k, "days_recorded": len(v), "mean": _r(statistics.fmean(v)),
                         "median": _r(stats.median(v))} for k, v in monthly.items()]}


def data_coverage(b: WearableBundle, metrics: Sequence[str]) -> dict[str, Any]:
    out = {}
    for m in metrics:
        flags = [v is not None for _, v in b.window(m)]
        n = sum(flags)
        gaps = [length for _, length in stats.runs([not f for f in flags])]
        out[m] = {"n_valid": n, "of_days": WINDOW_DAYS, "longest_gap_days": max(gaps, default=0),
                  "continuous": max(gaps, default=0) <= 1,
                  "availability": "complete" if n == WINDOW_DAYS else "good" if n >= 21 else
                                  "partial" if n >= MIN_VALID else "sparse" if n else "none",
                  "history_days": len(b.history(m))}
    return {"window": [str(b.window_start), str(b.end)], "metrics": out}


# --- B. descriptive statistics ----------------------------------------------

def summarize(b: WearableBundle, m: str, scope: str = "window") -> dict[str, Any]:
    xs = b.window_values(m) if scope == "window" else b.history_values(m)
    if not xs:
        return {"metric": m, "scope": scope, "n": 0, "description": f"no {m} data in the {scope}"}
    d = stats.describe(xs)
    return {"metric": m, "unit": _unit(m), "scope": scope, **{k: _r(v) if k != "n" else v for k, v in d.items()}}


_PCTS = (("_min", 0), ("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90), ("_max", 100))


def percentile_of(value: float, ref: dict[str, float]) -> float | None:
    pts = [(ref[k], p) for k, p in _PCTS if k in ref]
    if len(pts) < 2:
        return None
    if value <= pts[0][0]:
        return float(pts[0][1])
    for (x0, p0), (x1, p1) in zip(pts, pts[1:]):
        if value <= x1:
            return p0 + (p1 - p0) * (value - x0) / (x1 - x0) if x1 > x0 else float(p1)
    return float(pts[-1][1])


def cohort_position(b: WearableBundle, m: str, stat: str = "mean") -> dict[str, Any]:
    xs = b.window_values(m)
    if m not in b.cohort:
        return {"metric": m, "label": "no_cohort_reference", "description": f"no cohort reference for {m}"}
    if not xs:
        return {"metric": m, "label": "insufficient_data", "description": f"no {m} data in the window"}
    value = statistics.fmean(xs) if stat == "mean" else stats.median(xs)
    pct = percentile_of(value, b.cohort[m])
    third = "lowest third" if pct < 100 / 3 else "highest third" if pct > 200 / 3 else "middle third"
    return {"metric": m, "stat": stat, "value": _r(value), "unit": _unit(m), "percentile": _r(pct, 1),
            "tertile": third, "near_boundary": min(abs(pct - 100 / 3), abs(pct - 200 / 3)) < 2,
            "method": "linear interpolation between cohort min/p10/p25/p50/p75/p90/max"}


def baseline_compare(b: WearableBundle, m: str) -> dict[str, Any]:
    w, h = b.window_values(m), b.history_values(m)
    if not w or len(h) < 7:
        return {"metric": m, "label": "insufficient_data", "description": "need window data and >= 7 history days"}
    wm, hm, s = stats.median(w), stats.median(h), stats.nmad(h)
    z = (wm - hm) / s if s else 0.0
    label = ("well above baseline" if z > 2 else "above baseline" if z > 1 else
             "well below baseline" if z < -2 else "below baseline" if z < -1 else "within usual range")
    return {"metric": m, "unit": _unit(m), "window_median": _r(wm), "history_median": _r(hm), "history_nmad": _r(s),
            "robust_z": _r(z), "pct_change": _r(100 * (wm - hm) / hm if hm else None, 1), "label": label}


def _period(b: WearableBundle, m: str, name: str) -> list[float]:
    w = [v for _, v in b.window(m)]
    pick = {"window": w, "first_half": w[:14], "second_half": w[14:], "last_7": w[-7:], "prior_21": w[:21]}
    if name in pick:
        return [v for v in pick[name] if v is not None]
    if name == "history":
        return b.history_values(m)
    if name == "previous_28":
        start = b.window_start - timedelta(days=WINDOW_DAYS)
        return [v for d, v in b.history(m) if d >= start]
    raise ValueError(f"unknown period {name!r}")


def compare_periods(b: WearableBundle, m: str, period_a: str, period_b: str) -> dict[str, Any]:
    a, c = _period(b, m, period_a), _period(b, m, period_b)
    if len(a) < 2 or len(c) < 2:
        return {"metric": m, "label": "insufficient_data", "n_a": len(a), "n_b": len(c)}
    ma, mb = statistics.fmean(a), statistics.fmean(c)
    sd = ((statistics.variance(a) * (len(a) - 1) + statistics.variance(c) * (len(c) - 1)) / (len(a) + len(c) - 2)) ** 0.5
    d = (ma - mb) / sd if sd else 0.0
    size = "large" if abs(d) >= 0.8 else "medium" if abs(d) >= 0.5 else "small" if abs(d) >= 0.2 else "negligible"
    return {"metric": m, "unit": _unit(m), period_a: {"mean": _r(ma), "n": len(a)}, period_b: {"mean": _r(mb), "n": len(c)},
            "difference": _r(ma - mb), "pct_change": _r(100 * (ma - mb) / mb if mb else None, 1),
            "cohens_d": _r(d), "effect_size": size}


# --- C. trends and temporal dynamics ----------------------------------------

def excursion_count(b: WearableBundle, m: str, k: float = 1.5) -> dict[str, Any]:
    w = [v for _, v in b.window(m)]
    first = [v for v in w[:14] if v is not None]
    second = [(i, v) for i, v in enumerate(w[14:]) if v is not None]
    if len(first) < 5 or len(second) < 5:
        return _insufficient(m, len(first) + len(second), 10) | {
            "description": f"there are too few valid days of {m} in the halves to determine its excursion behaviour"}
    med, s = stats.median(first), stats.nmad(first)
    if statistics.pstdev(first + [v for _, v in second]) == 0:
        return {"metric": m, "label": "constant", "description": f"{m} was essentially constant across the window"}
    out = [(i, v) for i, v in second if abs(v - med) > k * s]
    above, below = sum(v > med for _, v in out), sum(v < med for _, v in out)
    flags = [False] * 14
    for i, _ in out:
        flags[i] = True
    run_lengths = [length for _, length in stats.runs(flags)]
    n, c = len(second), len(out)
    # Calibrated on WearableQA: the answer depends on the count alone (0 / 1-2 / 3-4 /
    # 5+ / nearly all of the second half); side and run flags are context only.
    label = ("none" if c == 0 else "couple (1-2)" if c <= 2 else "several (3-4)" if c <= 4 else
             "almost every day" if c >= n - 2 else "frequent (large share)")
    sustained = c >= 0.75 * n and (above == 0 or below == 0)
    return {"metric": m, "unit": _unit(m), "first_half_median": _r(med), "first_half_nmad": _r(s), "threshold_k": k,
            "second_half_valid_days": n, "excursion_days": c, "above": above, "below": below,
            "longest_run": max(run_lengths, default=0), "n_runs": len(run_lengths),
            "exclusively_one_side": c > 0 and (above == 0 or below == 0),
            "single_consecutive_run": c >= 2 and len(run_lengths) == 1,
            "sustained_shift_to_new_baseline": sustained, "label": label,
            "method": "second-half days farther than k x nMAD from the first-half median"}


_SHAPES = {
    "up": "rises overall across the window (an upward trend)",
    "down": "falls overall across the window (a downward trend)",
    "flat": "stays roughly flat across the window (no clear upward or downward trend)",
    "oscillating": "swings up and down repeatedly, with no single overall trend",
    "rise_then_flat": "rises early, then levels off and stays flat in the later part",
    "fall_then_flat": "falls early, then levels off and stays flat in the later part",
    "flat_then_rise": "stays roughly flat early, then rises in the later part",
    "flat_then_fall": "stays roughly flat early, then falls in the later part",
    "hump": "rises to a peak partway through, then falls back down (a single hump)",
    "dip": "dips to a low partway through, then rises back up (a single dip)",
}


def _line(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    slope = stats.theil_sen(xs, ys)
    return slope, stats.median([y - slope * x for x, y in zip(xs, ys)])


def _sse(xs, ys, slope, icpt) -> float:
    return sum((y - (icpt + slope * x)) ** 2 for x, y in zip(xs, ys))


def shape_of(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Classify a (day index, value) series into one of the ten trajectory shapes."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    scale = stats.nmad(ys) or (statistics.pstdev(ys) or 1.0)
    slope, icpt = _line(xs, ys)
    mk = stats.mann_kendall(ys)
    single = _sse(xs, ys, slope, icpt)

    def direction(seg_slope: float, span: float) -> str:
        r = seg_slope * span / scale
        return "up" if r > 0.8 else "down" if r < -0.8 else "flat"

    best = None
    for i in range(5, len(xs) - 4):
        l1, l2 = _line(xs[:i], ys[:i]), _line(xs[i:], ys[i:])
        sse = _sse(xs[:i], ys[:i], *l1) + _sse(xs[i:], ys[i:], *l2)
        if best is None or sse < best[0]:
            best = (sse, i, l1, l2)
    two_phase = best is not None and best[0] < 0.75 * single
    if two_phase:
        _, i, (s1, _), (s2, _) = best
        d1, d2 = direction(s1, xs[i - 1] - xs[0]), direction(s2, xs[-1] - xs[i])
        label = {("up", "flat"): "rise_then_flat", ("down", "flat"): "fall_then_flat",
                 ("flat", "up"): "flat_then_rise", ("flat", "down"): "flat_then_fall",
                 ("up", "down"): "hump", ("down", "up"): "dip", ("up", "up"): "up", ("down", "down"): "down"}.get((d1, d2))
        breakpoint = xs[i]
    else:
        label, breakpoint = None, None
    if label is None:
        overall = direction(slope, xs[-1] - xs[0])
        if overall == "flat" or mk["p"] >= 0.05:
            med = stats.median(ys)
            crossings = sum((a - med) * (c - med) < 0 for a, c in zip(ys, ys[1:]))
            label = "oscillating" if crossings >= len(ys) / 3 and scale / (abs(med) or 1) >= 0.08 else "flat"
            if overall != "flat" and mk["p"] < 0.05:
                label = overall
        else:
            label = overall
    return {"label": label, "description": _SHAPES[label], "theil_sen_slope_per_day": _r(slope, 4),
            "mann_kendall_z": _r(mk["z"]), "mann_kendall_p": _r(mk["p"], 4),
            "breakpoint_day_index": breakpoint, "two_phase_fit_gain": _r(1 - best[0] / single if best and single else 0.0)}


def quarter_shape(w: Sequence[float | None], threshold: float = 0.8) -> dict[str, Any] | None:
    """Five-way shape (up / down / hump / dip / flat) from the four weekly means of a
    28-day window, in units of the window's standard deviation. Calibrated on WearableQA."""
    valid = [v for v in w if v is not None]
    if len(valid) < 8:
        return None
    sd = statistics.pstdev(valid) or 1.0
    mu = statistics.fmean(valid)
    q = []
    for i in range(4):
        seg = [v for v in w[i * 7:(i + 1) * 7] if v is not None]
        if not seg:
            return None
        q.append((statistics.fmean(seg) - mu) / sd)
    trend, bend = q[3] - q[0], (q[1] + q[2]) / 2 - (q[0] + q[3]) / 2
    if abs(trend) >= abs(bend) and abs(trend) >= threshold:
        label = "up" if trend > 0 else "down"
    elif abs(bend) >= threshold:
        label = "hump" if bend > 0 else "dip"
    else:
        label = "flat"
    return {"label": label, "description": _SHAPES[label], "weekly_means_z": [_r(x) for x in q],
            "end_to_end_change_z": _r(trend), "middle_vs_ends_z": _r(bend)}


def trend_shape(b: WearableBundle, m: str) -> dict[str, Any]:
    w = [v for _, v in b.window(m)]
    points = [(i, v) for i, v in enumerate(w) if v is not None]
    if len(points) < MIN_VALID:
        return _insufficient(m, len(points), MIN_VALID)
    if statistics.pstdev([v for _, v in points]) == 0:
        return {"metric": m, "label": "flat", "description": _SHAPES["flat"] + " (constant)"}
    mk = stats.mann_kendall([v for _, v in points])
    shape = quarter_shape(w) or shape_of(points)
    return {"metric": m, "unit": _unit(m), "n_valid": len(points), **shape,
            "theil_sen_slope_per_day": _r(stats.theil_sen([i for i, _ in points], [v for _, v in points]), 4),
            "mann_kendall_z": _r(mk["z"]), "mann_kendall_p": _r(mk["p"], 4),
            "method": "weekly means in window-SD units: end-to-end change vs middle-vs-ends bend (threshold 0.8)"}


def _usual_range(b: WearableBundle, m: str) -> tuple[float, float] | None:
    """History median +- 2 nMAD (calibrated on WearableQA's anomaly questions)."""
    h = b.history_values(m)
    if len(h) < 10:
        return None
    med, s = stats.median(h), stats.nmad(h)
    return med - 2 * s, med + 2 * s


def anomaly_episode(b: WearableBundle, m: str) -> dict[str, Any]:
    rng = _usual_range(b, m)
    w = [v for _, v in b.window(m)]
    valid = [v for v in w if v is not None]
    if rng is None:
        return {"metric": m, "label": "insufficient_history", "description": "need >= 10 history days for a usual range"}
    if len(valid) < MIN_VALID:
        return _insufficient(m, len(valid), MIN_VALID)
    if statistics.pstdev(valid) == 0:
        return {"metric": m, "label": "constant", "description": f"{m} is essentially constant across the window"}
    lo, hi = rng
    outside = [v is not None and (v < lo or v > hi) for v in w]
    run_list = stats.runs(outside)
    episodes = [r for r in run_list if r[1] >= 2]
    spikes = [r for r in run_list if r[1] == 1]
    frac = sum(outside) / len(valid)
    states = [o for o, v in zip(outside, w) if v is not None]
    transitions = sum(a != c for a, c in zip(states, states[1:]))
    tail = run_list[-1] if run_list and run_list[-1][0] + run_list[-1][1] == WINDOW_DAYS else None
    trend = stats.mann_kendall(valid)
    if not run_list:
        label = "none"
    elif frac >= 0.9:
        label = "entire_window_outside"
    elif tail and tail[1] >= 7 and trend["p"] < 0.05:
        label = "drift_out_no_return"
    elif transitions >= 10 and len(episodes) <= 1:
        label = "in_and_out_repeatedly"
    elif not episodes:
        label = "single_day_spikes_only"
    else:
        label = {1: "one_episode", 2: "two_episodes", 3: "three_episodes"}.get(len(episodes), "four_or_more_episodes")
    descriptions = {
        "none": "stays within its usual range (from history) all window, with no sustained anomalous episode",
        "entire_window_outside": "sits outside its usual range for essentially the entire window",
        "drift_out_no_return": "gradually drifts out of its usual range and never returns",
        "in_and_out_repeatedly": "moves in and out of its usual range so repeatedly that there are no discrete episodes",
        "single_day_spikes_only": "has only brief single-day spikes outside its usual range",
        "one_episode": "shows exactly one sustained anomalous episode",
        "two_episodes": "shows exactly two separate sustained anomalous episodes",
        "three_episodes": "shows exactly three separate sustained anomalous episodes",
        "four_or_more_episodes": "shows four or more separate sustained anomalous episodes"}
    return {"metric": m, "unit": _unit(m), "description": f"{m} {descriptions[label]}",
            "usual_range": [_r(lo), _r(hi)], "sustained_episodes": len(episodes),
            "episode_lengths": [r[1] for r in episodes], "single_day_spikes": len(spikes),
            "fraction_outside": _r(frac), "in_out_transitions": transitions, "label": label,
            "method": "usual range = history median +- 2 nMAD; sustained episode = >= 2 consecutive days outside"}


def recovery_time(b: WearableBundle, m: str, k: float = 2.0) -> dict[str, Any]:
    """Calibrated on WearableQA (82% on its recovery questions): baseline = median of the
    window's first 7 days, scale = their SD; a deviation is |z| > k; recovery = days from
    the largest deviation's peak until |z| <= 1 holds for two consecutive days."""
    w = [v for _, v in b.window(m)]
    valid = [v for v in w if v is not None]
    base_days = [v for v in w[:7] if v is not None]
    if len(valid) < MIN_VALID or len(base_days) < 3:
        return _insufficient(m, len(valid), MIN_VALID)
    med, s = stats.median(base_days), statistics.pstdev(base_days) or 1e-9
    z = [None if v is None else (v - med) / s for v in w]
    dev = [x is not None and abs(x) > k for x in z]
    runs_ = stats.runs(dev)
    base = {"metric": m, "unit": _unit(m), "baseline_median_first_7_days": _r(med), "baseline_sd": _r(s), "k": k}
    if not runs_:
        return base | {"label": "within_normal", "description": f"{m} stayed within its normal range all window"}
    events = [r for r in runs_ if r[1] >= 2] or runs_
    start, length = max(events, key=lambda r: sum(abs(z[i]) for i in range(r[0], r[0] + r[1])))
    peak = max(range(start, start + length), key=lambda i: abs(z[i]))
    back = next((i for i in range(peak + 1, WINDOW_DAYS - 1)
                 if all(z[j] is not None and abs(z[j]) <= 1.0 for j in (i, i + 1))), None)
    days = None if back is None else back - peak
    label = ("no_recovery" if days is None or days >= 10 else "rapid" if days <= 2 else
             "moderate" if days <= 5 else "slow")
    descriptions = {"no_recovery": f"{m} did not return to baseline within the window (no recovery)",
                    "rapid": f"{m} snapped back rapidly (within ~1-2 days) after its largest deviation",
                    "moderate": f"{m} recovered over a moderate span (~3-5 days) after its largest deviation",
                    "slow": f"{m} recovered slowly (~6-9 days) after its largest deviation"}
    return base | {"largest_deviation_start_day": start, "deviation_length": length, "peak_day": peak,
                   "recovery_days": days, "deviated_again": back is not None and any(r[0] > back for r in runs_),
                   "label": label, "description": descriptions[label]}


def change_point(b: WearableBundle, m: str) -> dict[str, Any]:
    days = [(d, v) for d, v in b.window(m) if v is not None]
    if len(days) < MIN_VALID:
        return _insufficient(m, len(days), MIN_VALID)
    ys = [v for _, v in days]
    cps = stats.binary_segmentation(ys)
    bounds = [0, *cps, len(ys)]
    segments = [{"from": str(days[a][0]), "to": str(days[c - 1][0]), "mean": _r(statistics.fmean(ys[a:c]))}
                for a, c in zip(bounds, bounds[1:])]
    return {"metric": m, "unit": _unit(m), "change_dates": [str(days[i][0]) for i in cps], "segments": segments,
            "method": "binary segmentation of the mean, BIC penalty, min segment 5 days"}


# --- neutral pattern measurements: the agent supplies every definition, no thresholds or labels here ---

_SUBPERIODS = {"window": (0, WINDOW_DAYS), "first_half": (0, 14), "second_half": (14, WINDOW_DAYS),
               "last_7": (WINDOW_DAYS - 7, WINDOW_DAYS), "prior_21": (0, WINDOW_DAYS - 7)}


def deviation_runs(b: WearableBundle, m: str, reference: str, center: str, spread: str, k: float,
                   evaluate: str = "window") -> dict[str, Any]:
    """Days of the `evaluate` part of the window outside reference center +- k x spread, grouped into runs of
    consecutive days, each with its peak and the first later recorded day back inside the band."""
    ref = _period(b, m, reference)
    if len(ref) < 3:
        return {"metric": m, "error": f"too few {m} values in the reference period {reference!r} ({len(ref)})"}
    c = stats.median(ref) if center == "median" else statistics.fmean(ref)
    s = stats.nmad(ref) if spread == "nmad" else statistics.stdev(ref)
    lo, hi = c - k * s, c + k * s
    days = b.window(m)
    a, z = _SUBPERIODS[evaluate]
    part = days[a:z]
    flags = [v is not None and (v < lo or v > hi) for _, v in part]
    zf = (lambda v: _r((v - c) / s)) if s else (lambda v: None)
    runs_out = []
    for start, length in stats.runs(flags):
        seg = part[start:start + length]
        peak_d, peak_v = max(seg, key=lambda dv: abs(dv[1] - c))
        back = next((d for d, v in days[a + start + length:] if v is not None and lo <= v <= hi), None)
        runs_out.append({"start": str(seg[0][0]), "end": str(seg[-1][0]), "days": length,
                         "direction": "above" if peak_v > hi else "below", "peak_date": str(peak_d),
                         "peak_value": peak_v, "peak_z": zf(peak_v), "back_inside_on": str(back) if back else None,
                         "days_peak_to_back": (back - peak_d).days if back else None})
    outside = [{"date": str(d), "value": v, "z": zf(v)} for (d, v), f in zip(part, flags) if f]
    return {"metric": m, "unit": _unit(m),
            "reference": {"period": reference, "center": _r(c), "center_stat": center, "spread": _r(s),
                          "spread_stat": spread, "n": len(ref)},
            "k": k, "bounds": [_r(lo), _r(hi)],
            "evaluated": {"period": evaluate, "from": str(part[0][0]) if part else None,
                          "to": str(part[-1][0]) if part else None, "n_valid": sum(v is not None for _, v in part)},
            "n_outside": len(outside), "n_above": sum(o["value"] > hi for o in outside),
            "n_below": sum(o["value"] < lo for o in outside), "outside_days": outside, "runs": runs_out}


def _r2(ys: Sequence[float], fit: Sequence[float]) -> float | None:
    total = sum((y - statistics.fmean(ys)) ** 2 for y in ys)
    return _r(1 - sum((y - f) ** 2 for y, f in zip(ys, fit)) / total, 3) if total else None


def trajectory_profile(b: WearableBundle, m: str) -> dict[str, Any]:
    """How a metric moves across the window, in numbers: weekly means, a robust slope, linear and quadratic fits
    and where the highest and lowest days fall. Naming the shape is left to the reader."""
    days = b.window(m)
    pts = [(i, v) for i, (_, v) in enumerate(days) if v is not None]
    if len(pts) < 7:
        return {"metric": m, "error": f"too few {m} values in the window ({len(pts)})"}
    xs, ys = [float(i) for i, _ in pts], [v for _, v in pts]
    weekly = []
    for w in range(WINDOW_DAYS // 7):
        vals = [v for i, v in pts if 7 * w <= i < 7 * w + 7]
        weekly.append({"week": w + 1, "from": str(days[7 * w][0]), "mean": _r(statistics.fmean(vals)) if vals else None,
                       "n": len(vals)})
    lin = stats.least_squares([[x] for x in xs], ys)
    quad = stats.least_squares([[x, x * x] for x in xs], ys)
    out = {"metric": m, "unit": _unit(m), "n_valid": len(pts), "weekly_means": weekly,
           "theil_sen_slope_per_day": _r(stats.theil_sen(xs, ys), 4),
           "mann_kendall": {k: _r(v, 4) for k, v in stats.mann_kendall(ys).items()},
           "linear": {"slope_per_day": _r(lin[1], 4), "r2": _r2(ys, [lin[0] + lin[1] * x for x in xs])} if lin else None}
    if quad:
        vertex = -quad[1] / (2 * quad[2]) if quad[2] else None
        out["quadratic"] = {"curvature": _r(quad[2], 5),
                            "r2": _r2(ys, [quad[0] + quad[1] * x + quad[2] * x * x for x in xs]),
                            "vertex_day_index": _r(vertex, 1) if vertex is not None else None,
                            "vertex_inside_window": vertex is not None and 0 <= vertex <= WINDOW_DAYS - 1}
    for name, pick in (("max", max), ("min", min)):
        i, v = pick(pts, key=lambda p: p[1])
        out[name] = {"date": str(days[i][0]), "day_index": i, "value": v}
    return out


def blood_derived(b: WearableBundle) -> dict[str, Any]:
    """Indices computed from the supplied blood panel, as numbers only (no cut-offs or flags here):
    HOMA-IR = glucose (mg/dL) x insulin (uU/mL) / 405, TG/HDL ratio, non-HDL cholesterol = total - HDL."""
    bl = b.blood
    if not bl:
        return {"available": False, "error": "no blood panel was supplied"}
    need = {"homa_ir": ("glu", "ins"), "tg_hdl_ratio": ("tg", "hdl"), "non_hdl": ("chol", "hdl")}
    calc = {"homa_ir": lambda: bl["glu"] * bl["ins"] / 405, "tg_hdl_ratio": lambda: bl["tg"] / bl["hdl"],
            "non_hdl": lambda: bl["chol"] - bl["hdl"]}
    derived, missing = {}, {}
    for name, keys in need.items():
        absent = [k for k in keys if k not in bl or (k == "hdl" and not bl[k])]
        if absent:
            missing[name] = absent
        else:
            derived[name] = _r(calc[name]())
    return {"available": True, "markers": bl, "derived": derived, "not_computable": missing,
            "method": "HOMA-IR = glu x ins / 405; TG/HDL = tg / hdl; non-HDL = chol - hdl (units as supplied)"}


# --- D. cross-signal relationships ------------------------------------------

def _lag_pairs(b: WearableBundle, ma: str, mb: str, lag: int,
               period: str = "window") -> tuple[list[float], list[float]]:
    """Paired values a[t], b[t+lag] over the window or over the history before it."""
    days = b.window if period == "window" else b.history
    wa, wb = dict(days(ma)), dict(days(mb))
    xs, ys = [], []
    for d, va in wa.items():
        vb = wb.get(d + timedelta(days=lag))
        if va is not None and vb is not None:
            xs.append(va)
            ys.append(vb)
    return xs, ys


def _strength(r: float) -> str:
    return "strong" if abs(r) >= 0.6 else "moderate" if abs(r) >= 0.3 else "weak"


def _lagged(b: WearableBundle, ma: str, mb: str, max_lag: int, period: str) -> dict[int, dict[str, Any]]:
    by_lag: dict[int, dict[str, Any]] = {}
    for lag in range(-max_lag, max_lag + 1):
        xs, ys = _lag_pairs(b, ma, mb, lag, period)
        by_lag[lag] = {"r": _r(stats.spearman(xs, ys), 3) if len(xs) >= 3 else None, "n": len(xs)}
    return by_lag


def correlation_table(b: WearableBundle, ma: str, mb: str, max_lag: int = 3,
                      period: str = "window") -> dict[str, Any]:
    """Raw lagged Spearman coefficients with overlap counts and no fitted judgement."""
    return {
        "pair": [ma, mb],
        "period": period,
        "by_lag": _lagged(b, ma, mb, max_lag, period),
        "method": f"Spearman over {period} days; lag k pairs a[t] with b[t+k]",
    }


def _group(b: WearableBundle, group: Sequence[str], period: str) -> dict[str, Any]:
    """Same-day Spearman for each pair inside one group of metrics, with the mean and smallest |r|."""
    pairs = [{"pair": [ma, mb], **_lagged(b, ma, mb, 0, period)[0]} for ma, mb in combinations(group, 2)]
    rs = [abs(p["r"]) for p in pairs if p.get("r") is not None]
    return {"group": list(group), "pairs": pairs, "mean_abs_r": _r(statistics.fmean(rs)) if rs else None,
            "min_abs_r": _r(min(rs)) if rs else None, "pairs_with_r": len(rs)}


def pairwise_correlations(b: WearableBundle, metrics: Sequence[str], period: str = "window",
                          max_lag: int = 0, groups: Sequence[Sequence[str]] = ()) -> dict[str, Any]:
    """Raw Spearman coefficient for every requested metric pair (same day, and at each lag up to max_lag);
    for each group of metrics, its same-day pairs with their mean and smallest |r| (no ranking)."""
    if groups:
        return {"groups": [_group(b, g, period) for g in groups], "period": period,
                "method": f"Spearman over {period} days, same day, for every pair inside each group; no ranking"}
    rows = []
    for ma, mb in combinations(metrics, 2):
        by_lag = _lagged(b, ma, mb, max_lag, period)
        row = {"pair": [ma, mb], **by_lag[0]}
        if max_lag:
            row["by_lag"] = by_lag
        rows.append(row)
    return {
        "pairs": rows,
        "period": period,
        "method": f"Spearman over {period} days for all requested pairs, r/n same day"
                  + (f", by_lag for lags -{max_lag}..+{max_lag} (a[t] with b[t+k])" if max_lag else "")
                  + "; no ranking or strength threshold",
    }


def lagged_correlation(b: WearableBundle, ma: str, mb: str, max_lag: int = 3) -> dict[str, Any]:
    by_lag = {}
    for lag in range(-max_lag, max_lag + 1):
        xs, ys = _lag_pairs(b, ma, mb, lag)
        r = stats.spearman(xs, ys) if len(xs) >= 10 else None
        by_lag[lag] = {"r": _r(r, 3), "n": len(xs)}
    valid = {lag: v["r"] for lag, v in by_lag.items() if v["r"] is not None}
    if not valid:
        return {"pair": [ma, mb], "label": "insufficient_data", "by_lag": by_lag}
    # Calibrated on WearableQA: a same-day |r| >= 0.3 decides (strength and sign from lag 0);
    # otherwise the strongest other lag with |r| >= 0.3 is a lead-lag relation; else none.
    r0 = valid.get(0)
    if r0 is not None and abs(r0) >= 0.3:
        best, r = 0, r0
        label = f"same day, {_strength(r)}, {'positive' if r > 0 else 'inverse'}"
    else:
        best = max(valid, key=lambda lag: abs(valid[lag]))
        r = valid[best]
        if abs(r) < 0.3 or best == 0:
            label = "no consistent relationship at any lag"
        else:
            leader, follower = (ma, mb) if best > 0 else (mb, ma)
            label = f"{leader} leads {follower} by {abs(best)} day(s), {'same-direction' if r > 0 else 'opposite'} changes"
    unstable = any(v >= 0.3 for v in valid.values()) and any(v <= -0.3 for v in valid.values())
    return {"pair": [ma, mb], "by_lag": by_lag, "best_lag": best, "best_r": r, "strength": _strength(r),
            "sign_flips_across_lags": unstable, "label": label,
            "method": "Spearman over window days; lag k pairs a[t] with b[t+k] (k > 0: first metric leads)"}


def _well_covered(b: WearableBundle, metrics: Sequence[str]) -> list[str]:
    """Metrics recorded on every window day (WearableQA's pair/triplet candidates);
    falls back to >= 24 days when fewer than three are complete."""
    full = [m for m in metrics if len(b.window_values(m)) == WINDOW_DAYS]
    return full if len(full) >= 3 else [m for m in metrics if len(b.window_values(m)) >= 24]


def rank_pairs(b: WearableBundle, metrics: Sequence[str], max_lag: int = 3, top: int = 5) -> dict[str, Any]:
    ranked = []
    for ma, mb in combinations(_well_covered(b, metrics), 2):
        res = lagged_correlation(b, ma, mb, max_lag)
        if "best_r" in res:
            ranked.append({"pair": [ma, mb], "best_r": res["best_r"], "best_lag": res["best_lag"]})
    ranked.sort(key=lambda x: abs(x["best_r"]), reverse=True)
    return {"ranked": ranked[:top], "pairs_compared": len(ranked),
            "method": "max |Spearman r| over lags -3..+3, metrics recorded on every window day"}


def rank_triplets(b: WearableBundle, metrics: Sequence[str], top: int = 5) -> dict[str, Any]:
    usable = _well_covered(b, metrics)
    r = {}
    for ma, mb in combinations(usable, 2):
        xs, ys = _lag_pairs(b, ma, mb, 0)
        r[(ma, mb)] = stats.spearman(xs, ys) if len(xs) >= 10 else None
    ranked = []
    for tri in combinations(usable, 3):
        rs = [r.get(p) for p in combinations(tri, 2)]
        if all(x is not None for x in rs):
            ranked.append({"triplet": list(tri), "min_abs_r": _r(min(abs(x) for x in rs), 3),
                           "mean_abs_r": _r(statistics.fmean(abs(x) for x in rs), 3), "pair_r": [_r(x, 3) for x in rs]})
    # Calibrated on WearableQA: the weakest pair decides how consistently a triplet moves together.
    ranked.sort(key=lambda x: x["min_abs_r"], reverse=True)
    return {"ranked": ranked[:top],
            "method": "same-day Spearman over metrics recorded every window day; score = min |r| of the three pairs"}


# Fallback absolute cut-offs (favourable, unfavourable) when no cohort reference exists.
_ABSOLUTE = {"rhr": (60, 75), "steps": (10000, 5000), "hrv": (50, 30), "vo2max": (40, 30), "exercise_mets": (6, 4),
             "sleep_efficiency": (0.9, 0.8), "avg_stress_level": (25, 50)}


def favourability(b: WearableBundle, m: str) -> dict[str, Any]:
    xs = b.window_values(m)
    better = METRICS[m].better
    if not xs:
        return {"metric": m, "position": "unknown", "favourability": "unknown"}
    mean = statistics.fmean(xs)
    if m in b.cohort:
        pos = cohort_position(b, m)
        high = pos["tertile"] == "highest third"
        low = pos["tertile"] == "lowest third"
        src, extra = "cohort tertile", {"percentile": pos["percentile"]}
    elif m in _ABSOLUTE:
        good, bad = _ABSOLUTE[m]
        high, low = (mean >= good, mean <= bad) if better == "higher" else (mean >= bad, mean <= good)
        src, extra = "absolute cut-offs", {}
    else:
        return {"metric": m, "mean": _r(mean), "position": "unknown", "favourability": "unknown"}
    position = "high" if high else "low" if low else "middle"
    if better is None:   # U-shaped (e.g. sleep duration): the low end is the unfavourable one
        fav = "unfavourable" if position == "low" else "intermediate" if position == "middle" else "favourable"
    else:
        fav = ("intermediate" if position == "middle" else
               "favourable" if (position == "high") == (better == "higher") else "unfavourable")
    return {"metric": m, "mean": _r(mean), "position": position, "favourability": fav, "source": src, **extra}


_READABLE = {"rhr": "resting heart rate", "steps": "daily activity volume (steps)", "sleep_duration": "sleep duration",
             "hrv": "heart-rate variability", "avg_stress_level": "stress level", "vo2max": "VO2max"}


def _describe(f: dict[str, Any]) -> str:
    m, pos = f["metric"], f["position"]
    unit = METRICS[m].unit
    word = ({"low": "short", "high": "long"} if unit == "h" else {"low": "low", "high": "elevated"} if unit == "bpm"
            else {"low": "low", "high": "high"}).get(pos, "mid-range" if pos == "middle" else "unknown")
    return f"{word} {_READABLE.get(m, m.replace('_', ' '))}"


def concordance(b: WearableBundle, ma: str, mb: str) -> dict[str, Any]:
    """Whether two signals point the same way. Each is placed against the population (cohort
    tertiles, else cut-offs) as favourable / middle / unfavourable; a signal in the middle makes the
    pair intermediate. The label names both signals' directions."""
    fa, fb = favourability(b, ma), favourability(b, mb)
    pair = {fa["favourability"], fb["favourability"]}
    kind = ("unknown" if "unknown" in pair else "intermediate" if "intermediate" in pair else
            "concordant favourable" if pair == {"favourable"} else
            "concordant unfavourable" if pair == {"unfavourable"} else "discordant")
    joiner = " but " if kind == "discordant" else " together with "
    return {"signals": [fa, fb], "label": f"{kind}: {_describe(fa)}{joiner}{_describe(fb)}"}


_DEFAULT_PROXIES = {"avg_stress_level": ("rhr", "hrv"), "rhr": ("avg_stress_level", "hrv"),
                    "hrv": ("rhr", "avg_stress_level")}

# Known physiological co-movement (+1 same direction, -1 opposite), used when the
# target has no recorded data at all, so no relation can be fitted.
PROXY_SIGNS: dict[str, dict[str, int]] = {
    "avg_stress_level": {"rhr": 1, "hrv": -1},
    "rhr": {"avg_stress_level": 1, "hrv": -1},
    "hrv": {"rhr": -1, "avg_stress_level": -1},
    "active_burn": {"steps": 1, "exercise_hours": 1, "exercise_count": 1},
    "steps": {"active_burn": 1, "exercise_hours": 1},
    "exercise_hours": {"exercise_count": 1, "active_burn": 1},
    "exercise_count": {"exercise_hours": 1, "active_burn": 1},
    "exercise_avg_hr": {"exercise_mets": 1, "exercise_hours": 1},
    "exercise_mets": {"exercise_avg_hr": 1, "exercise_hours": 1},
    "sleep_duration": {"sleep_efficiency": 1, "deep_percentage": 1},
    "sleep_efficiency": {"sleep_duration": 1, "deep_percentage": 1},
    "deep_percentage": {"sleep_efficiency": 1, "rem_percentage": 1},
    "rem_percentage": {"deep_percentage": 1, "sleep_duration": 1},
}


def _signed_composite(b: WearableBundle, target: str) -> tuple[list[float | None], dict[str, int]]:
    signs = {p: s for p, s in PROXY_SIGNS.get(target, {}).items() if len(b.window_values(p)) >= 8}
    norm = {p: (statistics.fmean(b.window_values(p)), statistics.pstdev(b.window_values(p)) or 1.0) for p in signs}
    windows = {p: [v for _, v in b.window(p)] for p in signs}
    comp: list[float | None] = []
    for i in range(WINDOW_DAYS):
        zs = [s * (windows[p][i] - norm[p][0]) / norm[p][1] for p, s in signs.items() if windows[p][i] is not None]
        comp.append(statistics.fmean(zs) if zs else None)
    return comp, signs


def proxy_trajectory(b: WearableBundle, target: str, proxies: Sequence[str] | None = None) -> dict[str, Any]:
    if not b.values.get(target) and not proxies:
        # Target never recorded: reconstruct from physiologically linked signals.
        comp, signs = _signed_composite(b, target)
        shape = quarter_shape(comp)
        if not signs or shape is None:
            return {"target": target, "label": "undeterminable",
                    "description": f"the {target} trajectory cannot be determined from the available data"}
        return {"target": target, "proxies": signs, **shape,
                "method": "target not recorded: mean of sign-adjusted window z-scores of physiologically linked "
                          "signals, classified by weekly means"}
    if not proxies:
        proxies = [p for p in _DEFAULT_PROXIES.get(target, ()) if p in b.values]
        if not proxies:
            cands = []
            for p in METRICS:
                if p == target or p not in b.values:
                    continue
                pairs = [(v, b.values[p][d]) for d, v in b.history(target) if d in b.values[p]]
                if len(pairs) >= 30:
                    r = stats.spearman([x for x, _ in pairs], [y for _, y in pairs])
                    if r is not None:
                        cands.append((abs(r), p))
            proxies = [p for _, p in sorted(cands, reverse=True)[:3]]
    if not proxies:
        return {"target": target, "label": "undeterminable", "description": f"the {target} trajectory cannot be determined"}
    train = [([b.values[p][d] for p in proxies], v) for d, v in b.history(target)
             if all(d in b.values.get(p, {}) for p in proxies)]
    coefs = stats.least_squares([x for x, _ in train], [y for _, y in train]) if len(train) >= 30 else None
    if coefs is None:
        return {"target": target, "proxies": list(proxies), "label": "undeterminable",
                "description": f"the {target} trajectory cannot be determined from the available data"}
    windows = {p: dict(b.window(p)) for p in proxies}
    pred = []
    for i, (d, _) in enumerate(b.window(target)):
        xs = [windows[p][d] for p in proxies]
        if all(x is not None for x in xs):
            pred.append((i, coefs[0] + sum(c * x for c, x in zip(coefs[1:], xs))))
    if len(pred) < MIN_VALID:
        return {"target": target, "proxies": list(proxies), "label": "undeterminable",
                "description": f"too few window days with all proxies to reconstruct {target}"}
    shape = shape_of(pred)
    out = {"target": target, "proxies": list(proxies), "fit_days": len(train),
           "coefficients": [_r(c, 4) for c in coefs], "predicted_days": len(pred), **shape,
           "method": "same-day linear regression on history, applied to window proxies"}
    actual = [(i, v) for i, (_, v) in enumerate(b.window(target)) if v is not None]
    if len(actual) >= MIN_VALID:
        out["actual_shape"] = shape_of(actual)["label"]
    return out


# --- E. health inference ----------------------------------------------------

def blood_panel_assess(b: WearableBundle) -> dict[str, Any]:
    if not b.blood:
        return {"available": False, "description": "no blood panel in the input"}
    sex = str(b.profile.get("sex", "")).lower()[:1]
    markers = {}
    for key, value in b.blood.items():
        label, unit, rules = kb.BLOOD_RULES.get(key, (key, "", []))
        flag = "within reference"
        for rule in rules:
            if rule.get("sex") and rule["sex"] != sex:
                continue
            op, thr = next((o, t) for o, t in rule.items() if o in (">=", ">", "<", "<="))
            if {">=": value >= thr, ">": value > thr, "<": value < thr, "<=": value <= thr}[op]:
                flag = rule["flag"]
                break
        markers[key] = {"name": label, "value": value, "unit": unit, "flag": flag}
    derived = {}
    if "glu" in b.blood and "ins" in b.blood:
        homa = b.blood["glu"] * b.blood["ins"] / 405
        derived["homa_ir"] = {"value": _r(homa), "flag": "insulin resistant" if homa >= kb.HOMA_IR_RESISTANT else "normal"}
    if "tg" in b.blood and "hdl" in b.blood and b.blood["hdl"]:
        derived["tg_hdl_ratio"] = _r(b.blood["tg"] / b.blood["hdl"])
    if "chol" in b.blood and "hdl" in b.blood:
        derived["non_hdl"] = _r(b.blood["chol"] - b.blood["hdl"])
    lab_crit = {"triglycerides >= 150": b.blood.get("tg", 0) >= 150,
                "low HDL": markers.get("hdl", {}).get("flag") == "low",
                "fasting glucose >= 100": b.blood.get("glu", 0) >= 100}
    return {"available": True, "markers": markers, "derived": derived,
            "metabolic_syndrome_lab_criteria_met": [k for k, v in lab_crit.items() if v],
            "metabolic_syndrome_note": "ATP-III needs 3 of 5 criteria; waist and blood pressure are not in the data",
            "abnormal": {k: v["flag"] for k, v in markers.items() if v["flag"] != "within reference"}}


def metabolic_status(b: WearableBundle) -> dict[str, Any]:
    panel = blood_panel_assess(b)
    if not panel["available"]:
        return {"status": "unknown", "adverse_markers": []}
    adverse = []
    if panel["derived"].get("homa_ir", {}).get("flag") == "insulin resistant":
        adverse.append("HOMA-IR")
    for key in ("tg", "glu", "hgba1c", "hdl"):
        if key in panel["abnormal"]:
            adverse.append(panel["markers"][key]["name"])
    status = "adverse" if len(adverse) >= 2 else "favourable" if not adverse else "borderline"
    return {"status": status, "adverse_markers": adverse}


def fitness_profile(b: WearableBundle) -> dict[str, Any]:
    """Wearable fitness/activity level. Resting heart rate decides when it is out of the cohort's
    middle third, else daily steps do; METs and VO2max are reported but do not decide (calibrated
    on WearableQA phenotype questions outside the end-to-end sample: 65/65)."""
    comps = {m: favourability(b, m) for m in ("rhr", "steps", "exercise_mets", "vo2max") if m in b.values}
    deciding = [comps[m] for m in ("rhr", "steps") if m in comps and comps[m]["favourability"] != "unknown"]
    if not deciding:
        out: dict[str, Any] = {"components": comps, "overall": "unknown"}
        status = metabolic_status(b)["status"]
        if status != "unknown":   # no wearable data, but blood: the pattern the metabolic profile goes with
            out["expected_pattern_from_blood"] = (
                "an elevated resting heart rate with low daily activity (an unfit, sedentary pattern)"
                if status == "adverse" else "a low resting heart rate with high daily activity (a fit, active pattern)")
            out["note"] = ("no wearable records: expected pattern from the metabolic blood status (population-level "
                           "association, not a measurement)")
        return out
    decided = next((c for c in deciding if c["favourability"] != "intermediate"), deciding[0])
    return {"components": comps, "overall": decided["favourability"], "decided_by": decided["metric"],
            "note": "resting heart rate first, then daily steps; wearable proxies, not a graded exercise test"}


def phenotype_classify(b: WearableBundle) -> dict[str, Any]:
    fit, meta = fitness_profile(b), metabolic_status(b)
    # a single adverse marker (borderline) is not an adverse profile
    f, s = fit["overall"], {"borderline": "favourable"}.get(meta["status"], meta["status"])
    if f == "unknown" or s == "unknown":
        label = "insufficient data to combine wearable and blood profiles"
    elif f == "favourable" and s == "favourable":
        label = "concordant healthy phenotype: favourable wearable fitness/activity together with a favourable metabolic-blood profile"
    elif f == "unfavourable" and s == "adverse":
        label = "concordant adverse phenotype: low wearable fitness/activity together with an adverse metabolic-blood profile"
    elif f == "unfavourable" and s == "favourable":
        label = "discordant phenotype: low wearable fitness/activity BUT a favourable metabolic-blood profile"
    elif f == "favourable" and s == "adverse":
        label = "discordant phenotype: favourable wearable fitness/activity BUT an adverse metabolic-blood profile"
    else:
        label = "intermediate phenotype (near the cohort middle, no strong combined signal)"
    panel = blood_panel_assess(b)
    ab = panel.get("abnormal", {})
    # Most likely first: a specific lab pattern (iron-deficiency anaemia), then the fitness x metabolic
    # quadrant; single-lab conditions follow as alternatives (calibrated outside the end-to-end sample).
    candidates = []
    if "hb" in ab and ab.get("fer", "").startswith("low"):
        candidates.append("iron-deficiency anaemia")
    candidates += {("unfavourable", "favourable"): ["physical deconditioning without current metabolic consequence"],
                   ("unfavourable", "adverse"): ["sedentary cardiometabolic risk state"],
                   ("favourable", "adverse"): ["occult metabolic derangement despite preserved fitness"],
                   ("favourable", "favourable"): ["healthy active phenotype"]}.get((f, s), [])
    if ab.get("hgba1c") == "diabetes range" or ab.get("glu") == "diabetes range":
        candidates.append("overt type 2 diabetes mellitus")
    if len(panel.get("metabolic_syndrome_lab_criteria_met", [])) >= 3:
        candidates.append("metabolic syndrome (3 lab criteria met)")
    if ab.get("tsh", "").startswith("high"):
        candidates.append("subclinical hypothyroidism")
    return {"fitness": f, "metabolic": meta, "label": label, "differential_candidates": candidates}


def derive_findings(b: WearableBundle) -> list[str]:
    """Evidence-base keys supported by this user's data."""
    keys = []
    fit = fitness_profile(b)["components"]
    if fit.get("steps", {}).get("favourability") == "unfavourable":
        keys.append("low_steps")
    if fit.get("steps", {}).get("favourability") == "favourable":
        keys.append("high_steps")
    if fit.get("rhr", {}).get("favourability") == "unfavourable":
        keys.append("high_rhr")
    if fit.get("rhr", {}).get("favourability") == "favourable":
        keys.append("low_rhr")
    if b.window_values("sleep_duration") and statistics.fmean(b.window_values("sleep_duration")) < 7:
        keys.append("short_sleep")
    if b.window_values("bed_time_std") and statistics.fmean(b.window_values("bed_time_std")) > 60:
        keys.append("irregular_sleep")
    if b.window_values("sleep_efficiency") and statistics.fmean(b.window_values("sleep_efficiency")) < 0.85:
        keys.append("low_sleep_efficiency")
    if b.history_values("hrv") and baseline_compare(b, "hrv").get("label", "").startswith(("below", "well below")):
        keys.append("low_hrv")
    if (baseline_compare(b, "rhr").get("robust_z") or 0) > 1 and (baseline_compare(b, "hrv").get("robust_z") or 0) < -1:
        keys.append("rising_rhr_falling_hrv")
    panel = blood_panel_assess(b)
    if panel["available"]:
        ab = panel["abnormal"]
        if panel["derived"].get("homa_ir", {}).get("flag") == "insulin resistant":
            keys.append("insulin_resistance")
        if "tg" in ab:
            keys.append("high_triglycerides")
        if "alt" in ab or "ast" in ab:
            keys.append("elevated_liver_enzymes")
        if "hscrp" in ab:
            keys.append("high_crp")
    if fitness_profile(b)["overall"] == "unfavourable":
        keys.append("low_fitness")
    return keys


def evidence_lookup(b: WearableBundle, findings: Sequence[str] = ()) -> dict[str, Any]:
    keys = list(findings) or derive_findings(b)
    unknown = [k for k in keys if k not in kb.EVIDENCE]
    return {"findings": [k for k in keys if k in kb.EVIDENCE],
            "evidence": {k: kb.EVIDENCE[k] for k in keys if k in kb.EVIDENCE},
            "unknown_keys": unknown, "available_keys": sorted(kb.EVIDENCE) if unknown or not keys else None,
            "note": "population-level associations, not an individual diagnosis"}


def recommendation_policy(b: WearableBundle) -> dict[str, Any]:
    panel, keys = blood_panel_assess(b), set(derive_findings(b))
    ab = panel.get("abnormal", {}) if panel["available"] else {}
    rhr = b.window_values("rhr")
    red_flags = []
    if rhr and statistics.fmean(rhr) > 100:
        red_flags.append(("cardiology", "resting heart rate persistently above 100 bpm"))
    if ab.get("hscrp") == "acute inflammation range":
        red_flags.append(("medical review", "hs-CRP in the acute inflammation range"))
    eff, dur = b.window_values("sleep_efficiency"), b.window_values("sleep_duration")
    if (eff and statistics.fmean(eff) < 0.75) or (dur and statistics.fmean(dur) < 5):
        red_flags.append(("sleep medicine", "very poor sleep efficiency or very short sleep"))
    if red_flags:
        return {"level": "refer", "action": f"refer to {red_flags[0][0]} for specialist workup",
                "reasons": [r for _, r in red_flags]}
    # Level from the wearable fitness level (fitness_profile) and the activity volume against the
    # population: favourable -> maintain; middle -> reinforce the existing activity and recheck;
    # unfavourable -> initiate a lifestyle program (calibrated outside the end-to-end sample).
    fit = fitness_profile(b)["overall"]
    steps_pos = cohort_position(b, "steps").get("tertile", "") if "steps" in b.cohort and b.window_values("steps") else ""
    risk = ("hepatic and metabolic risk" if keys & {"elevated_liver_enzymes"} and keys & {"insulin_resistance", "high_triglycerides"}
            else "metabolic risk" if keys & {"insulin_resistance", "high_triglycerides"}
            else "chronic cardiometabolic disease risk")
    program = ("daily activity plus sleep-regularity program" if "irregular_sleep" in keys
               else "daily step-volume (activity) program")
    reasons = [f"wearable fitness {fit}", *([f"daily steps in the cohort's {steps_pos}"] if steps_pos else []), *sorted(keys)]
    if fit == "favourable":
        return {"level": "maintain", "action": "maintain the current favourable pattern; routine follow-up only",
                "reasons": reasons}
    if fit == "intermediate" or steps_pos.startswith("middle"):
        return {"level": "reinforce", "action": f"reinforce the {program} and recheck the wearable metrics in about "
                                                "3 months before any escalation", "reasons": reasons}
    return {"level": "initiate", "action": f"initiate a {program} targeting {risk}, with scheduled follow-up",
            "reasons": reasons}


# --- F. support and output --------------------------------------------------

def option_screen(b: WearableBundle) -> dict[str, Any]:
    out = {}
    for letter, text in b.options.items():
        flags = [reason for pattern, reason in kb.OPTION_RULES if re.search(pattern, text, re.I)]
        out[letter] = {"text": text, "violations": flags}
    return {"options": out, "note": "flags are rule-based hints; an option can still be correct when the data supports it"}


_STOP = set("the a an of in on to and or with its is are was be by over across this that for as at from it their "
            "than then not no".split())


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower().replace("_", " ")) if t not in _STOP}


def match_label_to_option(b: WearableBundle, label: str) -> dict[str, Any]:
    if not b.options:
        return {"ranked": [], "note": "this input has no options"}
    want = _tokens(label)
    seq = [t for t in re.findall(r"[a-z0-9]+(?:\.\d+)?", label.lower().replace("_", " ")) if t not in _STOP]
    ranked = []
    for letter, text in b.options.items():
        have = _tokens(text)
        words = " " + " ".join(t for t in re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower().replace("_", " "))
                               if t not in _STOP) + " "
        # tie-break: the longest run of the label's words that the option contains in order
        run = max((j - i for i in range(len(seq)) for j in range(i + 1, len(seq) + 1)
                   if f" {' '.join(seq[i:j])} " in words), default=0)
        ranked.append({"option": letter, "score": _r(len(want & have) / (len(want) or 1), 3), "run": run, "text": text})
    ranked.sort(key=lambda x: (x["score"], x["run"]), reverse=True)
    return {"label": label, "ranked": ranked[:3], "note": "lexical overlap; read the top options before choosing"}


def svg_chart(b: WearableBundle, metrics: Sequence[str]) -> str:
    """A minimal SVG line chart of the window, one normalised line per metric."""
    width, height, pad = 640, 240, 30
    colours = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>']
    for n, m in enumerate(metrics[:4]):
        pts = [(i, v) for i, (_, v) in enumerate(b.window(m)) if v is not None]
        if len(pts) < 2:
            continue
        lo, hi = min(v for _, v in pts), max(v for _, v in pts)
        span = (hi - lo) or 1
        coords = " ".join(f"{pad + i * (width - 2 * pad) / (WINDOW_DAYS - 1):.1f},"
                          f"{height - pad - (v - lo) / span * (height - 2 * pad):.1f}" for i, v in pts)
        lines.append(f'<polyline fill="none" stroke="{colours[n]}" stroke-width="2" points="{coords}"/>')
        lines.append(f'<text x="{pad}" y="{16 + 14 * n}" fill="{colours[n]}" font-size="12">'
                     f'{m} ({lo:g}-{hi:g} {_unit(m)})</text>')
    lines.append("</svg>")
    return "\n".join(lines)
