"""Independent check of data/vague_qa/user_NNN.jsonl: recompute every answer from the per-user CSV
and read the option TEXTS back, without importing build_vague_qa.py.

For every question and every reading listed in its gold_query (ranges x base):
  - recompute the value with plain pandas (trend: three methods),
  - parse each option's text into the set of values it stands for,
  - require: the correct option covers every recomputed value, and no other option covers any of them.
It also lists extreme values (outside the user's 0.5-99.5th percentile) inside the ranges asked about,
so they can be checked by hand.

    uv run --no-project --python 3.13 --with pandas --with numpy python scripts/verify_vague_qa.py 4 [5 6 ...]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PCT = {"giảm nhiều": (-1e9, -15), "giảm rõ": (-15, -5), "giảm nhẹ": (-5, -2), "gần như không đổi": (-2, 2),
       "tăng nhẹ": (2, 5), "tăng rõ": (5, 15), "tăng nhiều": (15, 1e9)}


def num(s: str) -> float:
    return float(s.replace(".", "").replace(",", ".")) if re.fullmatch(r"\d{1,3}(\.\d{3})+", s) else float(s)


def covers(text: str, op: str, v) -> bool:
    """Does option `text` stand for value `v`?"""
    if op in ("argmax", "argmin"):
        return text == v.strftime("%d/%m/%Y")
    if op == "count":
        n = 0 if text.startswith("không có") else int(text.split()[0])
        return n == v
    if op in ("compare", "trend"):
        lo, hi = next(r for k, r in PCT.items() if text.startswith(k))
        return lo <= v < hi
    if m := re.match(r"(cao hơn|thấp hơn) khoảng ([\d.,]+)–([\d.,]+)", text):     # signed difference
        a, b = num(m.group(2)), num(m.group(3))
        return (a <= v < b) if m.group(1) == "cao hơn" else (-b <= v < -a)
    if m := re.match(r"khoảng ([\d.,]+)–([\d.,]+)", text):                         # bins
        return num(m.group(1)) <= v < num(m.group(2))
    return abs(num(text.split()[0]) - v) < 1e-9                                    # exact value


def recompute(c: pd.DataFrame, g: dict) -> list:
    m, op = g["metric"], g["op"]
    win = lambda a, b: c.loc[a:b, m].dropna()
    out = []
    for a, b in g["ranges"]:
        w = win(a, b)
        if op == "value":
            out.append(float(w.iloc[0]))
        elif op == "mean":                    # "average" read as mean or median
            out += [w.mean(), w.median()]
        elif op in ("argmax", "argmin"):
            out.append(w.idxmax() if op == "argmax" else w.idxmin())
        elif op == "count":
            cmp, thr = g["where"].split()
            out.append(int((w < float(thr)).sum() if cmp == "<" else (w > float(thr)).sum()))
        elif op in ("compare", "diff"):
            for ba, bb in g["base"]:
                bw = win(ba, bb)
                for cur, base in ((w.mean(), bw.mean()), (w.median(), bw.median())):
                    out.append(100 * (cur / base - 1) if op == "compare" else cur - base)
        elif op == "trend":
            n = (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
            first = w[w.index < pd.Timestamp(a) + pd.Timedelta(days=n // 4)].mean()
            last = w[w.index > pd.Timestamp(b) - pd.Timedelta(days=n // 4)].mean()
            f30 = w[w.index < pd.Timestamp(a) + pd.Timedelta(days=30)].mean()
            l30 = w[w.index > pd.Timestamp(b) - pd.Timedelta(days=30)].mean()
            x = np.array([(d - pd.Timestamp(a)).days for d in w.index], dtype=float)
            k, i0 = np.polyfit(x, w.to_numpy(dtype=float), 1)
            out += [100 * (last / first - 1), 100 * (l30 / f30 - 1), 100 * k * (n - 1) / i0]
            fm = w[w.index < pd.Timestamp(a) + pd.Timedelta(days=n // 4)].median()       # the same with medians
            lm = w[w.index > pd.Timestamp(b) - pd.Timedelta(days=n // 4)].median()
            out += [100 * (lm / fm - 1), 100 * (w[w.index > pd.Timestamp(b) - pd.Timedelta(days=30)].median()
                                              / w[w.index < pd.Timestamp(a) + pd.Timedelta(days=30)].median() - 1)]
    return out


ACTIVITY = {"steps", "active_burn"}
NIGHT = {"sleep_duration", "sleep_efficiency", "deep_percentage", "rem_percentage", "hrv"}   # HRV is measured in sleep


def suspect(c: pd.DataFrame, metric: str) -> pd.Series:
    """Days whose `metric` value is probably not a whole day / night: the watch was worn only part of the day
    (under 2,500 steps, or no steps and under 100 active kcal), or the night was cut short or badly recorded (under 5 h, efficiency under 0.8)."""
    if metric in ACTIVITY:
        return (c["steps"] < 2500) | (c["steps"].isna() & (c["active_burn"] < 100))
    if metric in NIGHT:
        return (c["sleep_duration"] < 5) | (c["sleep_efficiency"] < 0.8)
    return pd.Series(False, index=c.index)


def main(users: list[int]) -> None:
    bad = 0
    for uid in users:
        c = pd.read_csv(ROOT / "data" / "wearable_users" / "daily_csv" / f"user_{uid:03d}.csv", parse_dates=["date"]).set_index("date")
        items = [json.loads(l) for l in open(ROOT / "data" / "vague_qa" / f"user_{uid:03d}.jsonl", encoding="utf-8")]
        for it in items:
            g, op = it["gold_query"], it["gold_query"]["op"]
            values = recompute(c[c.index <= it["today"]], g)
            right = it["options"][it["answer"]]
            wrong_hits = [k for k, t in it["options"].items() if k != it["answer"] and any(covers(t, op, v) for v in values)]
            ok = all(covers(right, op, v) for v in values) and not wrong_hits
            bad += not ok
            shown = [v.strftime("%d/%m") if hasattr(v, "strftime") else round(float(v), 2) for v in values]
            print(f"{'OK  ' if ok else 'FAIL'} {it['id']} {op:7s} {str(shown):44s} -> {right}" + (f"   ALSO TRUE: {wrong_hits}" if wrong_hits else ""))
            full = c[g["metric"]].dropna()
            lo, hi = full.quantile(0.005), full.quantile(0.995)
            extreme = (c[g["metric"]] < lo) | (c[g["metric"]] > hi)
            seen = set()
            for a, b in g["ranges"] + g.get("base", []):
                ext = c.loc[a:b, g["metric"]][extreme.loc[a:b]]
                new = [(d, v) for d, v in ext.items() if d not in seen]
                seen |= {d for d, _ in new}
                if new:
                    print(f"      extreme {g['metric']}: " + ", ".join(f"{d:%d/%m/%Y}={v:g}" for d, v in new))
            # robustness: the answer must not hinge on those extreme days (a device glitch, a partial day)
            if seen and op not in ("value", "argmax", "argmin"):
                clean = c.copy()
                clean.loc[extreme, g["metric"]] = np.nan
                again = recompute(clean[clean.index <= it["today"]], g)
                if not all(covers(right, op, v) for v in again):
                    bad += 1   # a count that includes an extreme day is no more certain than a mean that hinges on it
                    print(f"FRAGILE {it['id']}: without the extreme days -> "
                          f"{[round(float(v), 2) for v in again]}, no longer '{right}'")
            # robustness 2: partly-worn days and badly recorded nights sit inside the normal range, so the
            # percentile test above misses them; drop them and recompute
            sus = suspect(c, g["metric"])
            hit = sorted({d for a, b in g["ranges"] + g.get("base", []) for d in sus.loc[a:b][sus.loc[a:b]].index
                          if pd.notna(c.at[d, g["metric"]])})
            if hit and op in ("argmax", "argmin") and values[0] in hit:
                bad += 1
                print(f"SUSPECT {it['id']}: the answer day {values[0]:%d/%m/%Y} is a partly-worn day / bad night")
            elif hit and op not in ("value", "argmax", "argmin"):
                clean = c.copy()
                clean.loc[sus, g["metric"]] = np.nan
                again = recompute(clean[clean.index <= it["today"]], g)
                if not all(covers(right, op, v) for v in again):
                    shown_days = ", ".join(f"{d:%d/%m}" for d in hit[:8]) + (" ..." if len(hit) > 8 else "")
                    bad += 1   # a count that includes such days is no more certain than a mean that hinges on them
                    print(f"SUSPECT {it['id']}: without partly-worn days / bad nights ({shown_days}) -> "
                          f"{[round(float(v), 2) for v in again]}, no longer '{right}'")
            if op in ("count", "argmax", "argmin") and g["metric"] != "exercise_hours":   # a count / "which day" over a
                a, b = g["ranges"][0]                                                    # range with many missing days
                cov = c.loc[a:b, g["metric"]].notna().sum() / len(pd.date_range(a, b))
                if cov < 0.8:
                    bad += 1
                    print(f"COVERAGE {it['id']}: only {100 * cov:.0f}% of the days in {a}..{b} have {g['metric']}")
            if op in ("compare", "trend"):   # a % answer must sit >= 2 points inside its option (with and without those days)
                clean = c.copy()
                clean.loc[sus, g["metric"]] = np.nan
                lo, hi = next(r for k, r in PCT.items() if right.startswith(k))
                vals = values + recompute(clean[clean.index <= it["today"]], g)
                gap = min(min(v - lo, hi - v) for v in vals)
                if gap < min(2, (hi - lo) / 4):   # 1 point inside the narrow "gần như không đổi" (-2..2)
                    bad += 1
                    print(f"THIN {it['id']}: a reading is {gap:.1f} points from the edge of '{right}' "
                          f"({[round(float(v), 1) for v in vals]})")
            if op == "count":   # values on or near the threshold: "above 54" read as >= or rounding would change the count
                cmp, thr = g["where"].split()
                thr = float(thr)
                for a, b in g["ranges"]:
                    w = c.loc[a:b, g["metric"]].dropna()
                    near = w[(w - thr).abs() <= max(0.01 * abs(thr), 1e-9)]
                    if len(near):
                        bad += 1
                        print(f"BORDER {it['id']}: values within 1% of the threshold {thr:g}: "
                              + ", ".join(f"{d:%d/%m}={v:g}" for d, v in near.items()))
                        break
            if op in ("argmax", "argmin"):   # the answer day must stand out from the runner-up by >= 3%
                a, b = g["ranges"][0]
                w = c.loc[a:b, g["metric"]].dropna().sort_values(ascending=op == "argmin")
                gap = abs(w.iloc[0] - w.iloc[1]) / max(abs(w.iloc[1]), 1e-9)
                if gap < 0.03:
                    bad += 1
                    print(f"CLOSE {it['id']}: answer {w.index[0]:%d/%m}={w.iloc[0]:g} vs runner-up "
                          f"{w.index[1]:%d/%m}={w.iloc[1]:g} ({100 * gap:.1f}% apart)")
            if op in ("argmax", "argmin") and isinstance(values[0], pd.Timestamp) and values[0] in seen:
                print(f"      NOTE {it['id']}: the answer day itself is an extreme value - check it is real, not a glitch")
    print(f"\n{'ALL CORRECT' if not bad else f'{bad} FAILED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1])
