"""One pure function per wearable tool. Each takes the parsed bundle and resolved metric ids and returns a
plain dict of computed numbers and the method; the agent interprets them."""

from __future__ import annotations

import statistics
from datetime import date, timedelta
from itertools import combinations
from typing import Any, Sequence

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


# --- B. descriptive statistics ----------------------------------------------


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
        after = days[a + start + length:]
        back = next((d for d, v in after if v is not None and lo <= v <= hi), None)
        # settled = first of two consecutive recorded days within 1 spread of the center: a single day grazing
        # the band edge is not a recovery (calibrated on WearableQA recovery_time, 31% -> 52% rule agreement)
        near = [(d, abs(v - c) <= s) for d, v in after if v is not None]
        settled = next((d for (d, x), (_, y) in zip(near, near[1:]) if x and y), None)
        runs_out.append({"start": str(seg[0][0]), "end": str(seg[-1][0]), "days": length,
                         "direction": "above" if peak_v > hi else "below", "peak_date": str(peak_d),
                         "peak_value": peak_v, "peak_z": zf(peak_v), "back_inside_on": str(back) if back else None,
                         "days_peak_to_back": (back - peak_d).days if back else None,
                         "settled_on": str(settled) if settled else None,
                         "days_peak_to_settled": (settled - peak_d).days if settled else None})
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
