"""A demo recording in the device's CSV format from public data (PTT: one real person sitting, walking, running,
~24 min), for apps/live/replay.py. The activity labels are the dataset's; the dataset has no falls.

    .venv/Scripts/python make_demo_session.py s1     ->  results/demo_s1.csv
"""
import sys

import numpy as np
import pandas as pd

from rolling_check import FS, session_50hz
from validate_session import HERE

subject = sys.argv[1]
ppg, acc, act, _, _, info = session_50hz(subject)
out = HERE / "results" / f"demo_{subject}.csv"
pd.DataFrame({"timestamp_ms": np.arange(len(ppg)) * 1000 // FS, "accX_g": acc[:, 0], "accY_g": acc[:, 1],
              "accZ_g": acc[:, 2], "arm_pulse_raw": ppg, "activity": act, "fall": 0}).round(4).to_csv(out, index=False)
print(out, f"{len(ppg) / FS / 60:.1f} min", info)
