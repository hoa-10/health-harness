"""Can a lower PPG rate + sub-sample peak timing give 500 Hz-quality HRV? (decides the wrist board's rate)

Per-minute RMSSD / SDNN / stress index vs ECG on PTT sitting records, same gate as session.py.
Run: .venv/Scripts/python interp_test.py
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
import neurokit2 as nk
import wfdb
from scipy import signal as sps

import session as S
from bench import emulate_pulsesensor
from validate_session import fill_nan, HERE

RATES = (500, 100, 50)


def refine(clean, peaks, fs):
    """Sub-sample peak time: parabola through the 3 samples around each peak; on a clipped (flat) top,
    the middle of the plateau."""
    out = []
    for p in peaks:
        if p <= 0 or p >= len(clean) - 1:
            out.append(p / fs)
            continue
        top = clean[p]
        a, b = p, p
        while a > 0 and clean[a - 1] == top:
            a -= 1
        while b < len(clean) - 1 and clean[b + 1] == top:
            b += 1
        if b > a:
            out.append((a + b) / 2 / fs)
            continue
        y0, y1, y2 = clean[p - 1], clean[p], clean[p + 1]
        den = y0 - 2 * y1 + y2
        out.append((p + (0.5 * (y0 - y2) / den if den != 0 else 0)) / fs)
    return np.array(out)


def beats(sig, fs, how):
    """Beat times (s) and per-sample quality at the ORIGINAL rate, for one timing method."""
    up = how in ("upsample", "hybrid") and fs < 500
    work_fs = 500 if up else fs
    x = sps.resample_poly(sig, 500, fs) if up else np.asarray(sig, float)
    clean = nk.ppg_clean(x, sampling_rate=work_fs, method="elgendi")
    pk = np.asarray(nk.ppg_findpeaks(clean, sampling_rate=work_fs, method="elgendi")["PPG_Peaks"], int)
    _, pk = nk.signal_fixpeaks(pk, sampling_rate=work_fs, iterative=True, method="kubios")
    pk = np.asarray(pk, int)
    q = np.asarray(nk.ppg_quality(clean, pk, sampling_rate=work_fs, method="templatematch"), float)
    q = q[:: work_fs // fs] if up else q
    if how == "hybrid":
        # upsampled peak, but a clipped top (2+ equal samples at the original rate) -> middle of the plateau
        raw = np.asarray(sig, float)
        ceiling = raw.max()
        t = pk / work_fs
        for k, tk in enumerate(t):
            i = int(round(tk * fs))
            lo, hi = max(i - fs // 10, 0), min(i + fs // 10, len(raw) - 1)
            j = lo + int(np.argmax(raw[lo:hi + 1]))
            a = b = j
            while a > 0 and raw[a - 1] == raw[j]:
                a -= 1
            while b < len(raw) - 1 and raw[b + 1] == raw[j]:
                b += 1
            if b > a and raw[j] >= ceiling:       # only a real saturation, not 2 equal samples of a 10-bit peak
                t[k] = (a + b) / 2 / fs
    elif how == "parabola":
        # refine on the raw (unfiltered) samples: filtering would round a clipped top and hide the plateau
        t = refine(np.asarray(sig, float), pk, fs)
    else:
        t = pk / work_fs
    return t, q


def clip_top(sig, frac=0.09):
    """Saturate the top `frac` of samples, like the wrist board's PPG (9% of samples at the ceiling)."""
    return np.minimum(sig, np.quantile(sig, 1 - frac))


def run(rec):
    r = wfdb.rdrecord(str(HERE / "data" / rec))
    fs0 = int(r.fs)
    raw = fill_nan(r.p_signal[:, r.sig_name.index("pleth_3")])
    r_s = wfdb.rdann(str(HERE / "data" / rec), "atr").sample / fs0
    rows = []
    for fs in RATES:
        base = emulate_pulsesensor(sps.resample_poly(raw, fs, fs0) if fs != fs0 else raw, fs)
        for clipped in (False, True):
            sig = clip_top(base) if clipped else base
            for how in ("none", "parabola", "upsample", "hybrid"):
                if fs == 500 and how == "upsample":
                    continue
                t, q = beats(sig, fs, how)
                for i in range(int(len(sig) / fs // 60)):
                    t0 = i * 60
                    gate = np.min(q[t0 * fs:(t0 + 60) * fs]) >= S.Q_MIN
                    est = S.hrv_minute(t, t0) if gate else (np.nan,) * 3
                    ref = S.hrv_minute(r_s, t0)
                    rows.append(dict(rec=rec, fs=fs, clipped=clipped, how=how, minute=i, gate=gate,
                                     rmssd=est[0], sdnn=est[1], si=est[2],
                                     ref_rmssd=ref[0], ref_sdnn=ref[1], ref_si=ref[2]))
    print("done", rec, flush=True)
    return rows


if __name__ == "__main__":
    recs = [r for r in (HERE / "data" / "RECORDS").read_text().split() if r.endswith("_sit")]
    with Pool(6) as pool:
        df = pd.DataFrame([row for rows in pool.map(run, recs, chunksize=1) for row in rows])
    df.to_csv(HERE / "results" / "interp_test.csv", index=False)
    out = []
    for (clipped, fs, how), g in df.groupby(["clipped", "fs", "how"]):
        ok = g.dropna(subset=["rmssd", "ref_rmssd"])
        e = ok.rmssd - ok.ref_rmssd
        out.append(dict(clipped=clipped, fs=fs, timing=how, minutes_kept=round(100 * g.gate.mean()),
                        RMSSD_medAE=e.abs().median(), RMSSD_bias=e.mean(), RMSSD_LoA=1.96 * e.std(),
                        RMSSD_r=ok[["rmssd", "ref_rmssd"]].corr().iloc[0, 1],
                        SDNN_medAE=(ok.sdnn - ok.ref_sdnn).abs().median(),
                        SI_medAE=(ok.si - ok.ref_si).abs().median()))
    print(pd.DataFrame(out).sort_values(["clipped", "fs", "timing"], ascending=[True, False, True])
          .round(2).to_string(index=False))
