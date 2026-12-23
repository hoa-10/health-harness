"""Send a device recording CSV to the server as if both boards were streaming it, shifted to end now.

    python apps/live/replay.py recording.csv [--url http://127.0.0.1:8765] [--key dev] [--realtime]

Without --realtime everything is sent at once: start the server with MAX_LATE_MIN longer than the recording.
"""
import argparse
import time

import httpx
import numpy as np
import pandas as pd

FS, BATCH = 50, 500             # 10 s per request
ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--url", default="http://127.0.0.1:8765")
ap.add_argument("--key", default="dev")
ap.add_argument("--realtime", action="store_true")
a = ap.parse_args()

d = pd.read_csv(a.csv).drop_duplicates("timestamp_ms").sort_values("timestamp_ms")
pulse = next(c for c in ("arm_pulse_raw", "pulse_raw") if c in d)
t = (d.timestamp_ms - d.timestamp_ms.iloc[0]).to_numpy() / 1000
tu = np.arange(0, t[-1], 1 / FS)
idx = np.searchsorted(t, tu, side="right") - 1
ppg = np.interp(tu, t, d[pulse])
acc = np.column_stack([np.interp(tu, t, d[c]) for c in ("accX_g", "accY_g", "accZ_g")])
start = time.time() if a.realtime else (time.time() - 25) // 60 * 60 - len(tu) / FS     # last minute already settled
with httpx.Client(base_url=a.url, headers={"X-Device-Key": a.key}, timeout=60) as http:
    for i in range(0, len(tu), BATCH):
        s = slice(i, i + BATCH)
        if a.realtime:
            time.sleep(max(0, start + (i + BATCH) / FS - time.time()))
        t0 = round((start + i / FS) * 1000)
        imu = {"board": "imu", "t0_ms": t0, "acc": acc[s].round(4).tolist()}
        if "activity" in d:
            imu["activity"] = d.activity.to_numpy()[idx[s]][::2 * FS].tolist()           # one label per 2 s
        if "fall" in d:
            imu["fall"] = [int(x) for x in d.fall.to_numpy()[idx[s]]]
        good = ~np.isnan(ppg[s])
        batches = [imu] + ([{"board": "ppg", "t0_ms": t0, "pulse": ppg[s].round(1).tolist()}] if good.all() else [])
        for batch in batches:
            http.post("/ingest", json=batch).raise_for_status()
print(f"sent {len(tu) / FS / 60:.1f} min")
