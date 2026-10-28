"""Candidate questions for uid@today@type (value|when|count|compare|trend) that pass build_vague_qa's checks on the raw data AND on the data with
partly-worn days (steps < 2500) / bad nights (< 5 h or efficiency < 0.8) removed, with the same answer text.
Also: when -> runner-up >= 3% and answer not extreme; count -> no value within 2% of the threshold;
(metric, first range) used < 2 by the user's current questions; % answers >= 2 points inside their option."""
import sys, collections
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd() / "scripts"))
import build_vague_qa as b
b.UNIT.update(rem_percentage="%", sleep_efficiency="", exercise_mets="METs", bed_time_std="phút", avg_stress_level="điểm")
daily = pd.read_parquet(b.DAILY); daily["date"] = pd.to_datetime(daily["date"]).dt.date
clean = daily.copy()
act = (clean.steps < 2500) | (clean.steps.isna() & (clean.active_burn < 100))
night = (clean.sleep_duration < 5) | (clean.sleep_efficiency < 0.8)
clean.loc[act, ["steps", "active_burn"]] = np.nan
clean.loc[night, ["sleep_duration", "sleep_efficiency", "deep_percentage", "rem_percentage", "hrv"]] = np.nan   # HRV is measured in sleep
PCT = {"giảm nhiều": (-1e9, -15), "giảm rõ": (-15, -5), "giảm nhẹ": (-5, -2), "gần như không đổi": (-2, 2),
       "tăng nhẹ": (2, 5), "tăng rõ": (5, 15), "tăng nhiều": (15, 1e9)}
METRICS = ["steps", "active_burn", "sleep_duration", "deep_percentage", "rem_percentage", "rhr", "hrv", "avg_stress_level"]
THR = dict(steps=[3000, 4000, 5000, 6000, 8000, 10000, 12000, 15000], active_burn=[100, 200, 300, 400, 500, 600, 800, 1000],
           sleep_duration=[6, 6.5, 7, 7.5, 8, 8.5, 9], deep_percentage=[10, 12, 15, 20, 25], rem_percentage=[15, 20, 25, 30],
           rhr=[50, 55, 60, 65, 70, 75, 80], hrv=[30, 40, 50, 60, 80, 100], avg_stress_level=[20, 25, 30, 35, 40, 50])


def run(uid, t, q):
    out = []
    for d in (daily, clean):
        s = b.series(d, uid, q["metric"], t)
        rs = b.readings(q["time"], t); bs = b.readings(q["base"], t) if "base" in q else [None]
        ans = []
        for r in rs:
            for x in bs:
                a = b.compute(q, s, r, x); ans += a if isinstance(a, list) else [a]
        texts, gold, _ = b.build_options(q, ans, s, rs)
        out.append((texts[gold], ans, s, rs))
    if out[0][0] != out[1][0]:
        raise ValueError("changes without suspect days")
    return out[0][0], out[0][1] + out[1][1], out[0][2], out[0][3]   # answers with and without suspect days


def main(uid, today, typ):
    t = date.fromisoformat(today)
    used = collections.Counter((q["metric"], b.readings(q["time"], date.fromisoformat(q["today"]))[0]) for q in b.QUESTIONS if q["user"] == uid)
    months = [f"month:{(t.replace(day=1) - pd.DateOffset(months=k)).strftime('%Y-%m')}" for k in range(2, 12)]
    for m in METRICS:
        if daily[daily.user_id == uid][m].notna().sum() < 60: continue
        full = daily[daily.user_id == uid][m].dropna(); lo, hi = full.quantile(.005), full.quantile(.995)
        cands = []
        if typ == "value":
            W = dict(steps=1000, active_burn=100, sleep_duration=0.5, deep_percentage=2, rem_percentage=2, rhr=2, hrv=10, avg_stress_level=5)
            cands = [dict(metric=m, op="mean", options="bins", w=W[m], time=tm) for tm in ["this_month", "last_month"] + months[:3]]
        if typ == "when":
            cands = [dict(metric=m, op=op, options="dates", time=tm) for tm in ["this_month", "last_month"] + months[:4] for op in ("argmax", "argmin")]
        if typ == "count":
            cands = [dict(metric=m, op="count", cmp=c, thr=th, options="counts", time=tm) for tm in ["this_month", "last_month"] + months[:3] for th in THR[m] for c in "<>"]
        if typ == "compare":
            cands = [dict(metric=m, op="compare", options="pct", time=tm, base=bs) for tm in ["this_month", "last_month"] for bs in ["last_month"] + months if bs != tm]
        if typ == "trend":
            cands = [dict(metric=m, op="trend", options="pct", time=f"range:{(t.replace(day=1) - pd.DateOffset(months=k)).date()}..{t}") for k in range(3, 12)]
        for q in cands:
            q["qid"] = "x"
            try:
                txt, ans, s, rs = run(uid, t, q)
            except (ValueError, KeyError, StopIteration, ZeroDivisionError):
                continue
            if used[(m, rs[0])] >= 2: continue
            w, cov = b.window(s, rs[0])
            if typ in ("when", "count") and cov < 0.8 and m != "exercise_hours": continue   # a count / a "which day" over a month with many missing days is not certain
            if typ == "when":
                w = w.sort_values(ascending=q["op"] == "argmin")
                if abs(w.iloc[0] - w.iloc[1]) / abs(w.iloc[1]) < 0.03 or not lo <= w.iloc[0] <= hi: continue
            if typ == "count" and ((w - q["thr"]).abs() <= 0.02 * q["thr"]).any(): continue
            if typ == "count" and int(ans[0]) == 0: continue
            if q["options"] == "pct":   # >= 2 points inside the option (1 inside the narrow -2..2 one)
                lo, hi = next(r for k, r in PCT.items() if txt.startswith(k))
                if min(min(a - lo, hi - a) for a in ans) < min(2, (hi - lo) / 4): continue
            print(f"u{uid}@{today} {typ:7s} {m:16s} {q['time']:28s} {q.get('base',''):14s} {q['op']} {q.get('cmp','')}{q.get('thr','')} -> {txt}   {[round(float(a),1) if not isinstance(a, date) else a.isoformat() for a in ans]}  used {used[(m, rs[0])]}")


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")   # run from the repo root:
    # uv run --no-project --python 3.13 --with pyarrow --with pandas python scripts/search_vague_qa.py 10@2025-07-31@trend
    for spec in sys.argv[1:]:
        main(int(spec.split("@")[0]), spec.split("@")[1], spec.split("@")[2])
