"""Check every per-minute column of session.py against references, on two public datasets.

  wrist: PhysioNet Wrist PPG During Exercise (Jarchi & Casson 2017): wrist PPG + 9-axis IMU + chest ECG,
         walk / run / low- and high-resistance bike, 8 people, 256 Hz.
  ptt:   PhysioNet Pulse Transit Time PPG (Mehrgardt et al. 2022): finger PPG + 6-axis IMU + ECG,
         sit / walk / run, 22 people, 500 Hz (the only one with rest -> HRV, SDNN, stress).
PPG of both is converted to Pulse-Sensor form (bench.emulate_pulsesensor). Reference = ECG R-peaks.
Run: .venv/Scripts/python validate_session.py   ->  results/session_minutes.csv + summary
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.stats import spearmanr

import session as S
from bench import emulate_pulsesensor

HERE = Path(__file__).parent
WRIST_ACT = {"walk": "walking", "run": "running", "low_resistance_bike": "cycling_low",
             "high_resistance_bike": "cycling_high"}
PTT_ACT = {"sit": "sitting", "walk": "walking", "run": "running"}


def fill_nan(x):
    x = np.asarray(x, float)
    bad = np.isnan(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def load(ds, rec):
    path = str(HERE / ("data_wrist" if ds == "wrist" else "data") / rec)
    r = wfdb.rdrecord(path)
    fs = int(r.fs)
    col = lambda n: fill_nan(r.p_signal[:, r.sig_name.index(n)])
    r_s = wfdb.rdann(path, "atr").sample / fs
    if ds == "wrist":
        raw = col("wrist_ppg")
        # Shimmer wrist PPG is already upright (rises with blood volume); emulate expects reflectance -> negate
        ppg = emulate_pulsesensor(-raw, fs)
        acc = np.column_stack([col(f"wrist_wide_range_accelerometer_{a}") for a in "xyz"]) / 9.80665
        act = WRIST_ACT[rec.split("_", 1)[1]]
        info = {}
    else:
        ppg = emulate_pulsesensor(col("pleth_3"), fs)
        acc = np.column_stack([col(f"a_{a}") for a in "xyz"]) / 9.80665   # header says g, values are m/s^2
        act = PTT_ACT[rec.split("_")[1]]
        meta = dict(c.split(">: ") for c in " ".join(r.comments).replace("<", "\n").split("\n") if ">: " in c)
        info = {k: float(meta[k]) for k in ("age", "weight", "height") if k in meta}
    return ppg, acc, fs, r_s, act, info


def ref_rr(r_s, seg_id, active):
    """ECG RR (ms) and the same usability rule as the PPG side (still, plausible, within one source record)."""
    rr = np.diff(r_s) * 1000
    ok = np.array([300 <= rr[k] <= 2000 and seg_id[k] == seg_id[k + 1]
                   and not active[int(r_s[k]):int(r_s[k + 1]) + 1].any() for k in range(len(rr))], bool)
    return rr, ok


def run(args):
    """wrist: one record = one session. ptt: one subject's sit + walk + run records joined = one ~24 min session
    (label-free, so windows mix rest and movement as in real use). `activity` stands in for the HAR model."""
    ds, recs = args
    parts = [load(ds, r) for r in recs]
    fs = parts[0][2]
    ppg = np.concatenate([p[0] for p in parts])
    acc = np.concatenate([p[1] for p in parts])
    act = np.concatenate([[p[4]] * len(p[0]) for p in parts])
    off = np.cumsum([0] + [len(p[0]) / fs for p in parts])
    r_s = np.concatenate([p[3] + o for p, o in zip(parts, off)])
    seg_id = np.concatenate([[k] * len(p[3]) for k, p in enumerate(parts)])
    info = parts[0][5]
    prof = S.profile_block(info.get("age", 26), info.get("weight", 70), info.get("height", 170), "female")
    rows = S.minute_rows(ppg, fs, acc, fs, prof, activity=act)
    enmo = np.maximum(np.linalg.norm(acc, axis=1) - 1, 0) * 1000
    active = enmo[: len(enmo) // fs * fs].reshape(-1, fs).mean(1) > S.ENMO_ACTIVE_MG
    rr, ok = ref_rr(r_s, seg_id, active)
    out = []
    for i, row in enumerate(rows):
        t0 = i * 60
        ref = S.hr_windows(r_s, t0)
        ref = ref[~np.isnan(ref)]
        w = (r_s[:-1] >= t0 + 60 - S.HRV_MIN * 60) & (r_s[1:] < t0 + 60)
        rm, sd, si = S.hrv(rr[w], ok[w])
        labels = set(act[t0 * fs:(t0 + 60) * fs])
        out.append(dict(row, ds=ds, subject=recs[0].split("_")[0], minute=i, mixed=len(labels) > 1,
                        ref_hr_mean=ref.mean() if len(ref) >= 3 else np.nan,
                        ref_hr_min=ref.min() if len(ref) >= 3 else np.nan,
                        ref_hr_max=ref.max() if len(ref) >= 3 else np.nan,
                        ref_rmssd=rm, ref_sdnn=sd, ref_si=si, hrmax_pred=prof["hrmax_pred"]))
    print("done", ds, recs[0], flush=True)
    return out


def summarise(df):
    pd.set_option("display.width", 200)
    df["group"] = np.where(df.mixed, "mixed", df.activity)
    print(f"\n## 1. Heart rate per minute vs ECG (MAE bpm); minutes = {len(df)}")
    rows = []
    for (ds, grp), g in df.groupby(["ds", "group"]):
        r = dict(ds=ds, minute_activity=grp, minutes=len(g), coverage=100 * g.hr_mean.notna().mean())
        for k in ("hr_mean", "hr_min", "hr_max"):
            r[f"{k}_MAE"] = (g[k] - g[f"ref_{k}"]).abs().mean()
        r["pct_hrmax_MAE"] = (100 * (g.hr_mean - g.ref_hr_mean).abs() / g.hrmax_pred).mean()
        rows.append(r)
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    print("\n## 2. HRV / stress per minute (5-min look-back) vs ECG (same clean + still RR rule), PTT")
    s = df[df.ds == "ptt"]
    rows = []
    for k, ref in (("rmssd", "ref_rmssd"), ("sdnn", "ref_sdnn"), ("stress_si", "ref_si")):
        ok = s[[k, ref]].dropna()
        e = ok[k] - ok[ref]
        rows.append(dict(metric=k, minutes_with_value=f"{len(ok)}/{len(s)}", median_AE=e.abs().median(),
                         MAE=e.abs().mean(), bias=e.mean(), LoA=1.96 * e.std(), r=ok.corr().iloc[0, 1],
                         ref_median=ok[ref].median()))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("hrv_minutes by window activity:", s.groupby("group").hrv_minutes.mean().round(1).to_dict())

    print("\n## 3. IMU and energy columns by window activity (mean)")
    print(df.groupby(["ds", "group"])[["enmo", "active_seconds", "acc_peak", "mets", "kcal"]].mean().round(2)
          .to_string())


if __name__ == "__main__":
    out = HERE / "results" / "session_minutes.csv"
    if "--summary" not in sys.argv:
        jobs = [("wrist", [r]) for r in (HERE / "data_wrist" / "RECORDS").read_text().split()]
        ptt = (HERE / "data" / "RECORDS").read_text().split()
        jobs += [("ptt", [f"{s}_{a}" for a in ("sit", "walk", "run")]) for s in sorted({r.split("_")[0] for r in ptt})]
        with Pool(6) as pool:
            res = pool.map(run, jobs, chunksize=1)
        pd.DataFrame([row for rr in res for row in rr]).to_csv(out, index=False)
    summarise(pd.read_csv(out))
