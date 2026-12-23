"""Benchmark PPG beat detectors on Pulse-Sensor-like signals with an ECG reference.

Data: PhysioNet Pulse Transit Time PPG v1.1.0 (green finger PPG, 500 Hz, ECG R-peaks in .atr).
Run:  .venv/Scripts/python bench.py            -> results/*.csv + summary printed
      .venv/Scripts/python bench.py --check    -> self-check on a synthetic signal
"""
import sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import wfdb
from scipy import signal as sps

warnings.filterwarnings("ignore")
import neurokit2 as nk  # noqa: E402

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "results"
TOL = 0.150            # beat-matching tolerance (s), as in Charlton et al. 2022
HR_WIN, HRV_WIN = 10, 60


# ---------------------------------------------------------------- Pulse Sensor emulation
def emulate_pulsesensor(raw, fs, amp_counts=400, lpf_hz=4.0):
    """Green reflectance PPG -> what a Pulse Sensor + 10-bit ADC would output.
    Inverted (more blood = less reflected light), AC-coupled like the sensor's op-amp stage,
    centred at 512, quantised to 0..1023. The board's exact filter values are not published; 0.5-4 Hz
    first-order is assumed from similar single-op-amp PPG front ends.
    ponytail: one global gain per record; a real sensor's amplitude drifts with finger pressure."""
    x = -np.asarray(raw, float)
    b, a = sps.butter(1, [0.5, lpf_hz], "bandpass", fs=fs)  # sensor's analog RC/op-amp band
    x = sps.lfilter(b, a, x)                                 # causal, like real hardware
    lo, hi = np.percentile(x, [0.5, 99.5])
    x = 512 + (x - (lo + hi) / 2) * amp_counts / max(hi - lo, 1e-9)
    return np.clip(np.round(x), 0, 1023)


def resample(x, fs, fs_new):
    return x if fs_new == fs else sps.resample_poly(x, fs_new, fs)


# ---------------------------------------------------------------- detectors
def det_pulsesensor(sig, fs):
    """PulseSensor Playground's beat finder (PulseSensor.cpp processLatestSample), sample by sample."""
    dt = 1000.0 / fs
    t = last = 0.0
    IBI, P, T, thresh, pulse, first = 750, 512, 512, 550, False, True
    beats = []
    for i, s in enumerate(sig):
        t += dt
        N = t - last
        if s < thresh and N > (IBI // 5) * 3 and s < T:
            T = s
        if s > thresh and s > P:
            P = s
        if N > 250 and s > thresh and not pulse and N > (IBI // 5) * 3:
            pulse, IBI, last = True, int(t - last), t
            beats.append(i)
            first = False
        if s < thresh and pulse:
            pulse = False
            thresh = (P - T) / 2 + T
            P = T = thresh
        if N > 2500:                       # no beat for 2.5 s: reset
            thresh, P, T, last, IBI, pulse, first = 550, 512, 512, t, 600, False, True
    return np.array(beats, int)


def _clean(sig, fs):
    return nk.ppg_clean(sig, sampling_rate=fs, method="elgendi")


def det_nk(method):
    def f(sig, fs):
        return np.asarray(nk.ppg_findpeaks(_clean(sig, fs), sampling_rate=fs, method=method)["PPG_Peaks"], int)
    return f


def det_heartpy(sig, fs):
    import heartpy as hp
    x = hp.filter_signal(sig, [0.7, 3.5], sample_rate=fs, order=3, filtertype="bandpass")
    wd, _ = hp.process(x, fs, clean_rr=False)
    return np.setdiff1d(np.asarray(wd["peaklist"], int), np.asarray(wd["removed_beats"], int))


def det_pyppg(sig, fs):
    np.NaN = np.nan                    # pyPPG 1.0.x still uses np.NaN, removed in NumPy 2
    from pyPPG.fiducials import FpCollection
    s = SimpleNamespace(filt_sig=_clean(sig, fs), fs=fs)
    peaks, _ = FpCollection(s).get_peak_onset("PPGdet")
    return np.asarray(peaks, int)


DETECTORS = {
    "PulseSensor": det_pulsesensor,
    "Elgendi": det_nk("elgendi"),
    "MSPTDfast": det_nk("charlton"),
    "HeartPy": det_heartpy,
    "pyPPG": det_pyppg,
}


# ---------------------------------------------------------------- metrics
def match(peaks_s, r_s):
    """Shift PPG beats by the median pulse-arrival delay, then match 1:1 to ECG beats within TOL."""
    if len(peaks_s) < 3:
        return 0, len(r_s), len(peaks_s), np.nan
    j = np.searchsorted(r_s, peaks_s) - 1
    ok = j >= 0
    d = peaks_s[ok] - r_s[j[ok]]
    lag = np.median(d[(d > 0) & (d < 1.0)]) if np.any((d > 0) & (d < 1.0)) else 0.0
    exp = r_s + lag
    used = np.zeros(len(peaks_s), bool)
    tp = 0
    for e in exp:
        k = np.searchsorted(peaks_s, e)
        cand = [c for c in (k - 1, k) if 0 <= c < len(peaks_s) and not used[c] and abs(peaks_s[c] - e) <= TOL]
        if cand:
            used[min(cand, key=lambda c: abs(peaks_s[c] - e))] = True
            tp += 1
    return tp, len(r_s) - tp, len(peaks_s) - tp, lag


def hrv(ibi_s):
    """RMSSD, SDNN (ms) and Baevsky stress index as reported by Kubios (sqrt form, Mo = median RR)."""
    rr = np.asarray(ibi_s) * 1000
    if len(rr) < 10:
        return np.nan, np.nan, np.nan
    rmssd = np.sqrt(np.mean(np.diff(rr) ** 2))
    sdnn = np.std(rr, ddof=1)
    mo = np.median(rr)
    amo = 100 * np.mean(np.abs(rr - mo) <= 25)
    mxdmn = (rr.max() - rr.min()) / 1000
    si = np.sqrt(amo / (2 * mo / 1000 * mxdmn)) if mxdmn > 0 else np.nan
    return rmssd, sdnn, si


def ibis_in(b_s, t0, t1):
    w = b_s[(b_s >= t0) & (b_s < t1)]
    return np.diff(w)


def quality(sig, peaks, fs):
    """Per-sample template-matching quality 0..1 (Orphanidou et al. 2015, NeuroKit2)."""
    if len(peaks) < 4:
        return np.zeros(len(sig))
    return np.asarray(nk.ppg_quality(_clean(sig, fs), peaks, sampling_rate=fs, method="templatematch"), float)


def kubios_fix(peaks, fs):
    if len(peaks) < 10:
        return peaks
    _, fixed = nk.signal_fixpeaks(peaks, sampling_rate=fs, iterative=True, method="kubios")
    return np.asarray(fixed, int)


# ---------------------------------------------------------------- per record
def run_record(args):
    rec, fs_list = args
    r = wfdb.rdrecord(str(DATA / rec))
    fs0 = int(r.fs)
    raw = r.p_signal[:, r.sig_name.index("pleth_3")]
    r_s = wfdb.rdann(str(DATA / rec), "atr").sample / fs0
    act = rec.split("_")[1]
    dur = len(raw) / fs0
    beat_rows, hr_rows, hrv_rows = [], [], []

    for fs in fs_list:
        sig = emulate_pulsesensor(resample(raw, fs0, fs), fs)
        for name, det in DETECTORS.items():
            t = time.perf_counter()
            try:
                peaks = det(sig, fs)
            except Exception as e:                     # a detector failing on a record counts as no beats
                print(f"  {rec} {name} {fs}Hz failed: {type(e).__name__}", flush=True)
                peaks = np.array([], int)
            secs = time.perf_counter() - t
            variants = {"raw": peaks}
            if fs == 500 and act == "sit":
                variants["kubios"] = kubios_fix(peaks, fs)
            for var, pk in variants.items():
                p_s = np.sort(pk) / fs
                tp, fn, fp, lag = match(p_s, r_s)
                beat_rows.append(dict(rec=rec, act=act, fs=fs, method=name, fix=var, tp=tp, fn=fn, fp=fp,
                                      lag=lag, secs=secs))
                if var == "raw":
                    q = quality(sig, pk, fs)
                    for t0 in np.arange(0, dur - HR_WIN + 1e-9, HR_WIN):
                        ref, est = ibis_in(r_s, t0, t0 + HR_WIN), ibis_in(p_s, t0, t0 + HR_WIN)
                        if len(ref) < 2:
                            continue
                        hr_rows.append(dict(rec=rec, act=act, fs=fs, method=name, t0=t0,
                                            hr_ref=60 / np.median(ref),
                                            hr_est=60 / np.median(est) if len(est) >= 2 else np.nan,
                                            q=np.nanmean(q[int(t0 * fs):int((t0 + HR_WIN) * fs)])))
                if act == "sit":
                    for t0 in np.arange(0, dur - HRV_WIN + 1e-9, HRV_WIN):
                        ref = hrv(ibis_in(r_s, t0, t0 + HRV_WIN))
                        est = hrv(ibis_in(p_s, t0, t0 + HRV_WIN))
                        hrv_rows.append(dict(rec=rec, fs=fs, method=name, fix=var, t0=t0,
                                             rmssd_ref=ref[0], sdnn_ref=ref[1], si_ref=ref[2],
                                             rmssd_est=est[0], sdnn_est=est[1], si_est=est[2]))
    print(f"done {rec}", flush=True)
    return beat_rows, hr_rows, hrv_rows


# ---------------------------------------------------------------- summary
def summarise():
    b = pd.read_csv(OUT / "beats.csv")
    h = pd.read_csv(OUT / "hr.csv")
    v = pd.read_csv(OUT / "hrv.csv")

    g = b.groupby(["fs", "fix", "act", "method"])[["tp", "fn", "fp", "secs"]].sum()
    g["Se"] = 100 * g.tp / (g.tp + g.fn)
    g["PPV"] = 100 * g.tp / (g.tp + g.fp)
    g["F1"] = 2 * g.Se * g.PPV / (g.Se + g.PPV)
    print("\n## Beat detection (%)\n", g[["Se", "PPV", "F1", "secs"]].round(1).to_string())

    h["err"] = (h.hr_est - h.hr_ref).abs()
    hh = h.groupby(["fs", "act", "method"]).agg(
        MAE=("err", "mean"), within5=("err", lambda e: 100 * (e <= 5).mean()),
        coverage=("hr_est", lambda e: 100 * e.notna().mean()))
    for th in (0.8, 0.9, 0.95):
        k = h[h.act != "sit"].assign(keep=lambda d: d.q >= th)
        kk = k[k.keep].groupby(["fs", "act", "method"]).err.mean().rename("MAE_kept").to_frame()
        kk["kept_%"] = 100 * k.groupby(["fs", "act", "method"]).keep.mean()
        print(f"\n## HR while moving, only windows with quality >= {th}\n", kk.round(1).to_string())
    print("\n## HR in 10 s windows (MAE bpm; % windows within 5 bpm, missing counted as wrong)\n",
          hh.round(1).to_string())

    for k in ("rmssd", "sdnn", "si"):
        v[f"{k}_ae"] = (v[f"{k}_est"] - v[f"{k}_ref"]).abs()
    vv = v.groupby(["fs", "fix", "method"]).agg(
        n=("rmssd_ref", "size"),
        RMSSD_MAE=("rmssd_ae", "median"), SDNN_MAE=("sdnn_ae", "median"), SI_MAE=("si_ae", "median"),
        RMSSD_r=("rmssd_ae", lambda _: np.nan))
    for key, grp in v.groupby(["fs", "fix", "method"]):
        ok = grp[["rmssd_est", "rmssd_ref"]].dropna()
        vv.loc[key, "RMSSD_r"] = ok.corr().iloc[0, 1] if len(ok) > 2 else np.nan
    print("\n## HRV, sitting, 60 s windows (median abs error; r = Pearson for RMSSD)\n", vv.round(2).to_string())


def check():
    """Simulated 70 bpm PPG (NeuroKit2): every detector must find ~70 beats at ~0.857 s spacing."""
    fs = 500
    x = nk.ppg_simulate(duration=60, sampling_rate=fs, heart_rate=70, ibi_randomness=0.0, random_state=1,
                        motion_amplitude=0, powerline_amplitude=0, burst_number=0, drift=0)
    sig = emulate_pulsesensor(-x, fs)                 # emulate expects raw reflectance (inverted)
    for name, det in DETECTORS.items():
        p = det(sig, fs)
        print(f"{name:12s} beats={len(p)} median IBI={np.median(np.diff(p)) / fs:.3f}s")
        assert abs(len(p) - 70) <= 5 and abs(np.median(np.diff(p)) / fs - 60 / 70) < 0.02, name
    assert hrv(np.full(30, 1.0))[0] == 0
    tp, fn, fp, lag = match(np.arange(1, 20) + 0.3, np.arange(1, 20.0))
    assert (tp, fn, fp) == (19, 0, 0) and abs(lag - 0.3) < 1e-9
    print("check ok")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
        sys.exit()
    if "--summary" in sys.argv:
        summarise()
        sys.exit()
    OUT.mkdir(exist_ok=True)
    recs = (DATA / "RECORDS").read_text().split()
    recs = [r for r in recs if (DATA / f"{r}.dat").exists()]
    fs_list = [500, 100, 50]
    with Pool(6) as pool:
        res = pool.map(run_record, [(r, fs_list) for r in recs], chunksize=1)
    for i, name in enumerate(("beats", "hr", "hrv")):
        pd.DataFrame([row for rr in res for row in rr[i]]).to_csv(OUT / f"{name}.csv", index=False)
    summarise()
