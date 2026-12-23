"""Pulse Sensor raw PPG -> HR, RMSSD, Baevsky stress index. Pipeline chosen by bench.py (see RESULTS.md):
NeuroKit2 Elgendi clean + peaks -> Kubios artefact correction -> template-matching quality gate.

    from pipeline import extract
    out = extract(adc_values, fs=500)   # 10-bit ADC samples from the sensor
    out["hr"], out["rmssd"], out["stress_index"], out["windows"]
"""
import numpy as np
import neurokit2 as nk

Q_MIN = 0.9        # windows below this template-match quality are dropped (bench: r 0.43 -> 0.86 for RMSSD)


def baevsky_si(rr_ms):
    """Baevsky stress index, Kubios form: sqrt(AMo / (2 Mo MxDMn)), Mo = median RR, 50 ms bin."""
    rr = np.asarray(rr_ms, float)
    mo = np.median(rr)
    amo = 100 * np.mean(np.abs(rr - mo) <= 25)
    mxdmn = (rr.max() - rr.min()) / 1000
    return float(np.sqrt(amo / (2 * mo / 1000 * mxdmn))) if mxdmn > 0 else float("nan")


def extract(raw, fs=500, win_s=60):
    """Per-window HR/RMSSD/SI over good-quality windows, plus their medians.
    Use resting recordings for rmssd/stress_index (HRV is only meaningful at rest)."""
    clean = nk.ppg_clean(np.asarray(raw, float), sampling_rate=fs, method="elgendi")
    peaks = np.asarray(nk.ppg_findpeaks(clean, sampling_rate=fs, method="elgendi")["PPG_Peaks"], int)
    if len(peaks) < 10:
        return dict(hr=np.nan, rmssd=np.nan, stress_index=np.nan, windows=[])
    _, peaks = nk.signal_fixpeaks(peaks, sampling_rate=fs, iterative=True, method="kubios")
    peaks = np.asarray(peaks, int)
    q = np.asarray(nk.ppg_quality(clean, peaks, sampling_rate=fs, method="templatematch"), float)

    t = peaks / fs
    windows = []
    for t0 in np.arange(0, len(raw) / fs - win_s + 1e-9, win_s):
        sl = slice(int(t0 * fs), int((t0 + win_s) * fs))
        rr = np.diff(t[(t >= t0) & (t < t0 + win_s)]) * 1000
        if len(rr) < 10 or np.nanmin(q[sl]) < Q_MIN:
            continue
        windows.append(dict(t0=float(t0), hr=60000 / np.median(rr),
                            rmssd=float(np.sqrt(np.mean(np.diff(rr) ** 2))), stress_index=baevsky_si(rr)))
    med = lambda k: float(np.median([w[k] for w in windows])) if windows else float("nan")
    return dict(hr=med("hr"), rmssd=med("rmssd"), stress_index=med("stress_index"), windows=windows)


if __name__ == "__main__":
    # self-check on a simulated 65 bpm resting PPG, quantised like a 10-bit Pulse Sensor
    x = nk.ppg_simulate(duration=300, sampling_rate=500, heart_rate=65, random_state=0,
                        motion_amplitude=0, powerline_amplitude=0, burst_number=0)
    adc = np.round(512 + 200 * (x - x.mean()) / x.std() / 3)
    out = extract(adc, fs=500)
    print({k: round(v, 1) for k, v in out.items() if k != "windows"}, len(out["windows"]), "windows kept")
    assert abs(out["hr"] - 65) < 2 and len(out["windows"]) >= 4 and out["rmssd"] > 0
    print("ok")
