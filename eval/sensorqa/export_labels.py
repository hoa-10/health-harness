"""The ExtraSensory columns SensorQA-MC needs (timestamp and the labels of sensorqa_data.LABELS), one file per user
with the original name, so a run elsewhere (the HPC) does not carry the 225 sensor features (216 MB):

    .venv/Scripts/python eval/sensorqa/export_labels.py data/extrasensory_labels
    EXTRASENSORY_DIR=data/extrasensory_labels ...   # then load_user reads these files instead
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensorqa_data import EXTRASENSORY_DIR, LABELS  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
needed = {"timestamp", *(f"label:{c}" for cols in LABELS.values() for c in cols)}
for path in sorted(EXTRASENSORY_DIR.glob("*.features_labels.csv.gz")):
    df = pd.read_csv(path, usecols=lambda c: c in needed)
    df.to_csv(out / path.name, index=False, compression="gzip")
print(f"{len(list(out.glob('*.csv.gz')))} files, {sum(p.stat().st_size for p in out.glob('*.csv.gz')) / 1e6:.1f} MB in {out}")
