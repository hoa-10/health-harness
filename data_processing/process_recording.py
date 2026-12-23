"""Device recording CSV -> one row per minute CSV (session.minute_rows), saved next to the input.

    .venv/Scripts/python process_recording.py C:/Users/Admin/Downloads/sprinting_1222_01.csv \
        --age 22 --weight 65 --height 170 --sex male --start "2026-12-22 21:10"
    -> C:/Users/Admin/Downloads/sprinting_1222_01_minutes.csv

Input columns: timestamp_ms, accX_g/accY_g/accZ_g, a pulse column (arm_pulse_raw or pulse_raw),
optional activity (HAR model) and fall (fall model, 0/1). Rows are resampled to a uniform 50 Hz first.
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import session as S

FS = 50

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--age", type=float, required=True)
ap.add_argument("--weight", type=float, required=True)
ap.add_argument("--height", type=float, required=True)
ap.add_argument("--sex", choices=["male", "female"], required=True)
ap.add_argument("--start", help='"YYYY-MM-DD HH:MM" of the first sample (default: file time)')
a = ap.parse_args()

src = Path(a.csv)
d = pd.read_csv(src).sort_values("timestamp_ms").drop_duplicates("timestamp_ms")
pulse = next(c for c in ("arm_pulse_raw", "pulse_raw") if c in d)
t = (d.timestamp_ms - d.timestamp_ms.iloc[0]).to_numpy() / 1000
tu = np.arange(0, t[-1], 1 / FS)
idx = np.searchsorted(t, tu, side="right") - 1                 # labels: last value at or before each sample
gaps = np.diff(t)
if (gaps > 1).any():
    print(f"warning: {int((gaps > 1).sum())} gaps > 1 s (longest {gaps.max():.1f} s); values there are interpolated")

rows = S.minute_rows(
    np.interp(tu, t, d[pulse]), FS,
    np.column_stack([np.interp(tu, t, d[c]) for c in ("accX_g", "accY_g", "accZ_g")]), FS,
    S.profile_block(a.age, a.weight, a.height, a.sex),
    activity=d.activity.to_numpy()[idx] if "activity" in d else None,
    fall=d.fall.to_numpy()[idx] if "fall" in d else None,
    start=a.start or datetime.fromtimestamp(src.stat().st_mtime - t[-1]).strftime("%Y-%m-%d %H:%M"))

out = src.with_name(src.stem + "_minutes.csv")
pd.DataFrame(rows).round(2).to_csv(out, index=False)
print(f"{len(rows)} minute rows ({t[-1] / 60:.1f} min recorded) -> {out}")
