"""A SensorQA user's recording as the two tables the PHIA and PHA baselines analyse with pandas:
a daily table (minutes of each label per local day) and a table of label runs (one row per run of a reported
label, reported minutes joined across gaps of up to 5 minutes, as the harness's label_segments returns them)."""

from __future__ import annotations

import pandas as pd

from sensorqa_data import LABELS, episodes, load_user


def column(label: str) -> str:
    """A label as a column name: 'watching TV' -> 'watching_tv'."""
    return label.lower().replace(" ", "_").replace("-", "_")


COLUMNS = {label: column(label) for label in LABELS}


def daily_minutes(user: str) -> pd.DataFrame:
    """One row per local day (index `date`, a DatetimeIndex): recorded_minutes and each label's minutes."""
    df = load_user(user)
    rows = []
    for day, g in df.groupby("date"):
        rows.append({"date": pd.Timestamp(day), "recorded_minutes": len(g),
                     **{COLUMNS[l]: int((g[l] == 1).sum()) for l in LABELS}})
    out = pd.DataFrame(rows).set_index("date")
    out.index = pd.DatetimeIndex(out.index, name="date")
    return out


def label_runs(user: str) -> pd.DataFrame:
    """One row per run: start, end (local, naive datetimes), label (column-style name), reported minutes."""
    df = load_user(user)
    rows = []
    for label in LABELS:
        for s, e in episodes(df, label):
            n = int(((df["time"] >= s) & (df["time"] <= e) & (df[label] == 1)).sum())
            rows.append({"start": s.tz_localize(None).floor("min"), "end": e.tz_localize(None).floor("min"),
                         "label": COLUMNS[label], "minutes": n})
    return pd.DataFrame(rows, columns=["start", "end", "label", "minutes"]).sort_values("start").reset_index(drop=True)
