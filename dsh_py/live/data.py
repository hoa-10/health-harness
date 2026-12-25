"""Per-minute records of the user's own device (one row per minute, see data_processing/session.py), local time.

    {"kind": "live", "profile": {...}, "minutes": [{"time": "2026-12-23 21:05", "activity": "walking",
                                                    "hr_mean": 98.2, ..., "fall": "no"}, ...]}
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

TIME_FORMAT = "%Y-%m-%d %H:%M"
UNKNOWN = "unknown"      # a stretch without a model label (no IMU data)

# numeric columns the tools read: id -> (unit, meaning)
COLUMNS: dict[str, tuple[str, str]] = {
    "hr_mean": ("bpm", "mean heart rate of the minute"),
    "hr_min": ("bpm", "lowest 10-second heart rate of the minute"),
    "hr_max": ("bpm", "highest 10-second heart rate of the minute"),
    "pct_hrmax": ("%", "heart rate as a share of the age-predicted maximum"),
    "rmssd": ("ms", "heart-rate variability (RMSSD) of the 5 minutes ending here, only while still"),
    "sdnn": ("ms", "heart-rate variability (SDNN) of the 5 minutes ending here, only while still"),
    "stress_si": ("index", "Baevsky stress index of the 5 minutes ending here, only while still; higher = more tense. "
                  "Square-root (Kubios) scale: the 80-150 often quoted at rest is about 9-12 here; cutoffs are not settled"),
    "hrv_minutes": ("min", "clean, still minutes behind the HRV and stress values (of the last 5)"),
    "mets": ("MET", "energy intensity estimated from heart rate"),
    "kcal": ("kcal", "energy used in the minute, estimated from heart rate"),
    "enmo": ("mg", "movement intensity"),
    "active_seconds": ("s", "seconds of the minute in movement"),
    "acc_peak": ("g", "largest acceleration"),
    "ppg_quality": ("0-1", "pulse signal quality; heart values are left out when it is poor"),
}
_PART = re.compile(r"^(.+) (\d+)s$")


@dataclass
class LiveBundle:
    minutes: list[tuple[datetime, dict[str, Any]]] = field(default_factory=list)   # sorted, local time
    profile: dict[str, Any] = field(default_factory=dict)
    question: str = ""
    options: dict[str, str] = field(default_factory=dict)      # never set: this input is free text
    kind: str = "live"

    def between(self, start: datetime, end: datetime) -> list[tuple[datetime, dict[str, Any]]]:
        return [(t, r) for t, r in self.minutes if start <= t <= end]


def is_live(data: Any) -> bool:
    return getattr(data, "kind", None) == "live"


def activity_seconds(summary: str | None) -> list[tuple[str, int]]:
    """A row's activity in time order: "walking" -> [("walking", 60)], "sitting 24s -> walking 36s" -> both."""
    if not summary:
        return [(UNKNOWN, 60)]
    parts = [_PART.match(p.strip()) for p in summary.split(" -> ")]
    return [(m[1], int(m[2])) for m in parts] if all(parts) else [(summary, 60)]


def bundle_from_json(data: dict[str, Any] | str, question: str = "") -> LiveBundle:
    data = json.loads(data) if isinstance(data, str) else data
    return LiveBundle(sorted(((datetime.strptime(r["time"], TIME_FORMAT), r) for r in data.get("minutes") or []),
                             key=lambda x: x[0]), dict(data.get("profile") or {}), question)


def describe_data(b: LiveBundle) -> str:
    """The records described, not listed: the values are read with the tools."""
    if not b.minutes:
        return "The device has no recorded minutes in this period."
    days: dict[Any, list[datetime]] = {}
    for t, _ in b.minutes:
        days.setdefault(t.date(), []).append(t)
    count = Counter(k for _, r in b.minutes for k in COLUMNS if r.get(k) is not None)
    return "\n".join([
        "One record per minute from the user's wearable (pulse sensor + motion sensor), local time. Minutes without "
        "a record are missing: the device was off or not connected.",
        "Recorded: " + "; ".join(f"{d} ({d:%a}) {ts[0]:%H:%M}-{ts[-1]:%H:%M}, {len(ts)} minutes"
                                 for d, ts in days.items()) + ".",
        f"Latest record: {b.minutes[-1][0]:%Y-%m-%d %H:%M}.",
        "Columns (pass these ids to the tools), with the number of minutes that have a value:",
        *(f"- {k} [{u}, {count[k]} min]: {text}" for k, (u, text) in COLUMNS.items()),
        "Each record also has the activity recognised by a model and whether a fall was detected. Heart values are "
        "missing when the pulse signal was poor, which is common while moving; HRV and stress exist only after about "
        "3 still minutes.",
        "The values are not shown here: read them with the tools.",
    ])


def render_input(question: str, b: LiveBundle) -> str:
    profile = "=== USER PROFILE ===\n" + ", ".join(f"{k}: {v}" for k, v in b.profile.items() if v is not None) \
        + "\n\n" if b.profile else ""
    return f"{profile}=== DEVICE RECORDS ===\n{describe_data(b)}\n\n=== QUESTION ===\n{question}"
