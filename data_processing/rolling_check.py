"""Live use: each minute is computed from the last 5 min only (server.py), not from the whole session.
Does that keep the accuracy? PTT subjects, sit + walk + run joined, PPG and IMU at the device's 50 Hz.

    .venv/Scripts/python rolling_check.py [n_subjects]
"""
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import signal as sps

import session as S
from validate_session import HERE, load, ref_rr

FS = 50


def session_50hz(subject):
    """(ppg, acc, activity, ECG R-peaks s, record id per R-peak, profile info) of one joined session."""
    parts = [load("ptt", f"{subject}_{a}") for a in ("sit", "walk", "run")]
    ppg = np.concatenate([sps.resample_poly(p[0], FS, p[2]) for p in parts])
    acc = np.concatenate([sps.resample_poly(p[1], FS, p[2], axis=0) for p in parts])
    n = [len(sps.resample_poly(p[0], FS, p[2])) for p in parts]
    act = np.concatenate([[p[4]] * k for p, k in zip(parts, n)])
    off = np.cumsum([0] + n) / FS
    r_s = np.concatenate([p[3] + o for p, o in zip(parts, off)])
    seg = np.concatenate([[i] * len(p[3]) for i, p in enumerate(parts)])
    return ppg, acc, act, r_s, seg, parts[0][5]


def run(subject):
    warnings.filterwarnings("ignore")
    ppg, acc, act, r_s, seg, _ = session_50hz(subject)
    whole = S.minute_rows(ppg, FS, acc, FS, activity=act)
    per_s = np.maximum(np.linalg.norm(acc, axis=1) - 1, 0)[: len(acc) // FS * FS].reshape(-1, FS).mean(1) * 1000
    rr, ok = ref_rr(r_s, seg, per_s > S.ENMO_ACTIVE_MG)
    out = []
    for i in range(len(whole)):
        a, b = max(0, i + 1 - S.HRV_MIN) * 60 * FS, (i + 1) * 60 * FS
        roll = S.minute_rows(ppg[a:b], FS, acc[a:b], FS, activity=act[a:b])[-1]
        ref = S.hr_windows(r_s, i * 60)
        w = (r_s[:-1] >= (i + 1 - S.HRV_MIN) * 60) & (r_s[1:] < (i + 1) * 60)
        rm, _, si = S.hrv(rr[w], ok[w])
        out.append(dict(subject=subject, minute=i, activity=whole[i]["activity"],
                        ref_hr=np.nanmean(ref), ref_rmssd=rm, ref_si=si,
                        **{f"{k}_{n}": r[k] for n, r in (("whole", whole[i]), ("roll", roll))
                           for k in ("hr_mean", "rmssd", "stress_si")}))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    subjects = sorted({r.split("_")[0] for r in (HERE / "data" / "RECORDS").read_text().split()})[:n]
    with Pool(min(8, n)) as pool:
        d = pd.DataFrame([r for rr in pool.map(run, subjects, chunksize=1) for r in rr])
    d.to_csv(HERE / "results" / "rolling_check.csv", index=False)
    rows = []
    for how in ("whole", "roll"):
        for k, ref in (("hr_mean", "ref_hr"), ("rmssd", "ref_rmssd"), ("stress_si", "ref_si")):
            x = d[[f"{k}_{how}", ref]].dropna()
            e = x.iloc[:, 0] - x.iloc[:, 1]
            rows.append(dict(metric=k, method=how, minutes=f"{len(x)}/{len(d)}", MAE=e.abs().mean(),
                             medAE=e.abs().median(), LoA=1.96 * e.std(), r=x.corr().iloc[0, 1]))
    print(pd.DataFrame(rows).sort_values("metric").round(2).to_string(index=False))
