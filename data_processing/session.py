"""One session of raw Pulse Sensor PPG + IMU -> one row per minute + a profile block.
No activity labels are used in any computation: every number comes from the signals and the user's
age / weight / height / sex.

    from session import minute_rows, profile_block
    rows = minute_rows(ppg, 50, acc_g, 50, profile_block(22, 65, 170, "male"),
                       activity=df.activity, fall=df.fall, start="2026-12-22 21:00")

`acc_g` is (n, 3) acceleration in g. `activity` and `fall` are the on-device models' outputs, one per IMU
sample (or None). A row reports the minute's activity as one label, or as a short time-ordered summary when it
changed ("sitting 24s -> walking 36s", see activity_summary), and fall = "yes" if any sample flagged one.
HR, energy and IMU columns describe that minute. HRV / stress describe the 5 min ending at that minute
(updated every minute), from RR intervals that are clean (PPG quality >= Q_MIN) and still (no second with
ENMO > 45 mg), wherever they fall. Methods and their checks: RESULTS.md, VALIDATION.md.
"""
from datetime import datetime, timedelta

import numpy as np
import neurokit2 as nk
from scipy import signal as sps

from pipeline import baevsky_si

Q_MIN = 0.9            # quality gate chosen in bench.py
ENMO_ACTIVE_MG = 45    # wrist ENMO above this = not sedentary (Hildebrand et al. 2014)
HRV_MIN = 5            # HRV look-back: the standard short-term HRV length (Task Force 1996)
MIN_STILL_S = 180      # HRV needs >= 3 min of clean, still RR in the window (validate_session.py: 1-2 min
                       # of stillness between movement gives RMSSD errors ~10 ms)


def hrmax(age):
    """Tanaka et al. 2001."""
    return 208 - 0.7 * age


def profile_block(age, weight_kg, height_cm, sex, rhr=None):
    """Once per session. vo2max (Uth et al. 2004) needs the session's resting HR."""
    h = height_cm / 100
    s = 5 if sex == "male" else -161
    return dict(age=age, weight_kg=weight_kg, height_cm=height_cm, sex=sex,
                bmi=round(weight_kg / h ** 2, 1),
                bmr_kcal_day=round(10 * weight_kg + 6.25 * height_cm - 5 * age + s),       # Mifflin-St Jeor 1990
                hrmax_pred=round(hrmax(age)),
                vo2max_est=round(15.3 * hrmax(age) / rhr, 1) if rhr else None)


UP_FS = 500       # below this, PPG is interpolated to 500 Hz before peak detection (interp_test.py)


def ppg_beats(ppg, fs):
    """Beats (s) after Kubios correction and the per-sample quality (at `fs`), as in pipeline.py.
    Low rates are upsampled to 500 Hz first, and a peak clipped at the ADC/op-amp ceiling is timed at the middle
    of its plateau: at 50 Hz this matches 500 Hz HRV accuracy (interp_test.py)."""
    raw = np.asarray(ppg, float)
    missing = np.isnan(raw)
    if missing.mean() > 0.9:                        # no sensor: nothing to detect
        return np.array([]), np.zeros(len(raw))
    up = fs < UP_FS and UP_FS % fs == 0
    work_fs = UP_FS if up else fs
    x = sps.resample_poly(raw, UP_FS, fs) if up else raw
    clean = nk.ppg_clean(x, sampling_rate=work_fs, method="elgendi")
    peaks = np.asarray(nk.ppg_findpeaks(clean, sampling_rate=work_fs, method="elgendi")["PPG_Peaks"], int)
    if len(peaks) < 10:
        return np.array([]), np.zeros(len(raw))
    _, peaks = nk.signal_fixpeaks(peaks, sampling_rate=work_fs, iterative=True, method="kubios")
    peaks = np.asarray(peaks, int)
    q = np.asarray(nk.ppg_quality(clean, peaks, sampling_rate=work_fs, method="templatematch"), float)
    q = q[:: work_fs // fs][: len(raw)]
    q[missing] = 0                            # missing samples (BLE dropout) are not good signal
    t = peaks / work_fs
    raw = np.where(missing, -np.inf, raw)
    ceiling = raw.max()
    for k, tk in enumerate(t):                      # clipped top -> middle of the plateau
        i = int(round(tk * fs))
        lo, hi = max(i - fs // 10, 0), min(i + fs // 10, len(raw) - 1)
        j = lo + int(np.argmax(raw[lo:hi + 1]))
        if raw[j] < ceiling:
            continue
        a = b = j
        while a > 0 and raw[a - 1] == ceiling:
            a -= 1
        while b < len(raw) - 1 and raw[b + 1] == ceiling:
            b += 1
        if b > a:
            t[k] = (a + b) / 2 / fs
    return t, q


def hr_windows(beats_s, t0, q=None, fs=None, win=10, n=6):
    """HR (bpm) of each 10 s window of one minute; NaN when <2 IBIs or quality below Q_MIN."""
    out = []
    for k in range(n):
        a, b = t0 + k * win, t0 + (k + 1) * win
        ibi = np.diff(beats_s[(beats_s >= a) & (beats_s < b)])
        ok = len(ibi) >= 2 and (q is None or np.nanmean(q[int(a * fs):int(b * fs)]) >= Q_MIN)
        out.append(60 / np.median(ibi) if ok else np.nan)
    return np.array(out)


def hrv_minute(beats_s, t0):
    rr = np.diff(beats_s[(beats_s >= t0) & (beats_s < t0 + 60)]) * 1000
    if len(rr) < 10:
        return np.nan, np.nan, np.nan
    return float(np.sqrt(np.mean(np.diff(rr) ** 2))), float(np.std(rr, ddof=1)), baevsky_si(rr)


def keytel_kcal_min(hr, age, weight_kg, sex):
    """Energy expenditure from heart rate (Keytel et al. 2005), kJ/min -> kcal/min."""
    if sex == "male":
        kj = -55.0969 + 0.6309 * hr + 0.1988 * weight_kg + 0.2017 * age
    else:
        kj = -20.4022 + 0.4472 * hr - 0.1263 * weight_kg + 0.074 * age
    return kj / 4.184


def clean_rr(beats_s, q, fs_ppg, active):
    """RR (ms) of consecutive beats and whether each is usable for HRV: plausible, PPG quality >= Q_MIN over
    the interval, and no active second (`active`: one bool per second) in it."""
    rr = np.diff(beats_s) * 1000
    ok = np.array([300 <= rr[k] <= 2000
                   and np.min(q[int(beats_s[k] * fs_ppg):int(beats_s[k + 1] * fs_ppg) + 1]) >= Q_MIN
                   and not active[int(beats_s[k]):int(beats_s[k + 1]) + 1].any() for k in range(len(rr))], bool)
    return rr, ok


def hrv(rr, ok):
    """RMSSD from successive pairs of usable RR only, SDNN and stress index from usable RR."""
    succ = np.diff(rr)[ok[:-1] & ok[1:]]
    if rr[ok].sum() < MIN_STILL_S * 1000 or len(succ) < 30:
        return np.nan, np.nan, np.nan
    good = rr[ok]
    return float(np.sqrt(np.mean(succ ** 2))), float(np.std(good, ddof=1)), baevsky_si(good)


MIN_RUN_S = 4         # an activity shorter than this (2 HAR labels) is a flicker, merged into its neighbour


def activity_summary(labels, fs):
    """One minute of per-sample HAR labels -> "walking", or "sitting 24s -> walking 36s" in time order."""
    lab = np.asarray(labels).astype(str)
    cut = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    runs = [[l[0], len(l)] for l in np.split(lab, cut)]
    long = [r for r in runs if r[1] >= MIN_RUN_S * fs] or [max(runs, key=lambda r: r[1])]
    merged = []
    for name, n in long:                                    # flickers dropped, neighbours with the same label joined
        if merged and merged[-1][0] == name:
            merged[-1][1] += n
        else:
            merged.append([name, n])
    if len(merged) == 1:
        return merged[0][0]
    total = sum(n for _, n in merged)
    secs = [round(60 * n / total) for _, n in merged]       # flicker time shared out, so the parts sum to 60 s
    secs[-1] = 60 - sum(secs[:-1])
    return " -> ".join(f"{name} {sec}s" for (name, _), sec in zip(merged, secs))


def minute_rows(ppg, fs_ppg, acc_g, fs_imu, profile=None, activity=None, fall=None, start="1970-01-01 00:00"):
    """One row per full minute (a trailing partial minute is dropped)."""
    beats, q = ppg_beats(ppg, fs_ppg)
    acc = np.asarray(acc_g, float)
    vm = np.linalg.norm(acc, axis=1)
    enmo = np.maximum(vm - 1, 0) * 1000                                     # van Hees et al. 2013, mg
    per_s = enmo[: len(enmo) // fs_imu * fs_imu].reshape(-1, fs_imu).mean(1)
    active = per_s > ENMO_ACTIVE_MG
    not_still = ~(per_s <= ENMO_ACTIVE_MG)                                  # moving, or no IMU data (NaN)
    rr, ok = clean_rr(beats, q, fs_ppg, not_still) if len(beats) > 1 else (np.array([]), np.array([], bool))
    act = np.asarray(activity).astype(str) if activity is not None else None
    f = np.asarray(fall, float) > 0 if fall is not None else None
    t_start = datetime.strptime(start, "%Y-%m-%d %H:%M")
    rows = []
    for i in range(int(min(len(ppg) / fs_ppg, len(acc) / fs_imu) // 60)):
        t0 = i * 60
        hrs = hr_windows(beats, t0, q, fs_ppg)
        good = hrs[~np.isnan(hrs)]
        hr_ok = len(good) >= 3
        hr_mean = float(good.mean()) if hr_ok else np.nan
        w = (beats[:-1] >= t0 + 60 - HRV_MIN * 60) & (beats[1:] < t0 + 60)
        rmssd, sdnn, si = hrv(rr[w], ok[w])
        if profile and hr_ok:          # never below resting metabolism (Mifflin-St Jeor)
            kcal = max(keytel_kcal_min(hr_mean, profile["age"], profile["weight_kg"], profile["sex"]),
                       profile["bmr_kcal_day"] / 1440)
            mets = kcal / (3.5 * profile["weight_kg"] / 200)                 # ACSM: kcal/min = MET*3.5*kg/200
        else:
            kcal = mets = np.nan
        s = slice(t0 * fs_imu, (t0 + 60) * fs_imu)
        imu = not np.isnan(vm[s]).all()
        row = dict(
            time=(t_start + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M"),
            activity=activity_summary(act[s], fs_imu) if act is not None else None,
            hr_mean=hr_mean, hr_min=float(good.min()) if hr_ok else np.nan,
            hr_max=float(good.max()) if hr_ok else np.nan,
            pct_hrmax=100 * hr_mean / hrmax(profile["age"]) if profile and hr_ok else np.nan,
            rmssd=rmssd, sdnn=sdnn, stress_si=si,
            hrv_minutes=round(float(rr[w][ok[w]].sum()) / 60000, 1),          # clean + still time behind HRV
            mets=mets, kcal=kcal,
            enmo=float(np.nanmean(enmo[s])) if imu else np.nan,
            active_seconds=int(active[t0:t0 + 60].sum()) if imu else np.nan,
            acc_peak=float(np.nanmax(vm[s])) if imu else np.nan,
            fall=("yes" if f[s].any() else "no") if f is not None else None,
            ppg_quality=float(np.mean(q[t0 * fs_ppg:(t0 + 60) * fs_ppg])) if len(q) else 0.0)
        rows.append(row)
    return rows


if __name__ == "__main__":
    # self-check: 10 min simulated PPG at 65 bpm; IMU still for 5 min, then moving (1.5 g) for 5 min;
    # HAR labels switch at 4.5 min; the fall model flags one fall over 3 samples at 6:40
    fs = 50
    x = nk.ppg_simulate(duration=600, sampling_rate=500, heart_rate=65, random_state=0,
                        motion_amplitude=0, powerline_amplitude=0, burst_number=0)[::10]
    acc = np.tile([0.0, 0.0, 1.0], (600 * fs, 1))
    acc[300 * fs:, 2] = 1.5
    prof = profile_block(30, 70, 175, "male")
    act = np.array(["sitting"] * (270 * fs) + ["walking"] * (330 * fs))
    fall = np.zeros(600 * fs)
    fall[400 * fs:400 * fs + 3] = 1
    rows = minute_rows(x, fs, acc, fs, prof, act, fall)
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    assert len(rows) == 10 and all(abs(r["hr_mean"] - 65) < 3 for r in rows)
    r4, r5, r6, r9 = rows[4], rows[4], rows[6], rows[9]
    assert (rows[3]["activity"], r4["activity"]) == ("sitting", "sitting 30s -> walking 30s")
    assert [r["fall"] for r in rows] == ["no"] * 6 + ["yes"] + ["no"] * 3
    flick = ["sitting"] * 20 * fs + ["walking"] * 2 * fs + ["sitting"] * 38 * fs    # 2 s blip = noise
    assert activity_summary(flick, fs) == "sitting"
    assert np.isnan(rows[1]["rmssd"]) and rows[4]["rmssd"] > 0 and rows[4]["hrv_minutes"] > 3   # needs 3 min still
    assert np.isnan(r9["rmssd"]) and r9["hrv_minutes"] == 0 and r9["active_seconds"] == 60 and r9["enmo"] == 500
    k = max(keytel_kcal_min(rows[0]["hr_mean"], 30, 70, "male"), 1649 / 1440)
    assert abs(rows[0]["kcal"] - k) < 1e-9 and abs(rows[0]["mets"] - k / (3.5 * 70 / 200)) < 1e-9
    assert prof["bmi"] == 22.9 and prof["hrmax_pred"] == 187 and prof["bmr_kcal_day"] == round(700 + 1093.75 - 150 + 5)
    # dropouts: a lost PPG minute gives no HR, a lost IMU is not "still" (no HRV), and neither breaks the other
    x2, acc2 = x.copy(), acc.copy()
    x2[60 * fs:120 * fs] = np.nan
    acc2[:300 * fs] = np.nan
    r = minute_rows(x2, fs, acc2, fs, prof)
    assert np.isnan(r[1]["hr_mean"]) and r[1]["ppg_quality"] < 0.05 and abs(r[3]["hr_mean"] - 65) < 3
    assert np.isnan(r[4]["rmssd"]) and np.isnan(r[0]["enmo"]) and r[7]["enmo"] == 500
    assert np.isnan(minute_rows(np.full(60 * fs, np.nan), fs, acc[:60 * fs], fs, prof)[0]["hr_mean"])
    print("ok", prof)
