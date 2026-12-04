"""Minute-level sensor input (SensorQA over ExtraSensory): one record per recorded minute with the activity and
context labels the user reported for it, in local time.

The data comes as JSON (see `bundle_from_json`):
    {"kind": "sensor", "timezone": "America/Los_Angeles", "labels": [every label the user could report],
     "minutes": [["2015-08-26 00:06", ["lying down", "at home"]], ...]}
and the request as text with === QUESTION === / === OPTIONS === sections, as for WearableQA.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from dsh_py.wearable.data import parse_wearable_input

TIME_FORMAT = "%Y-%m-%d %H:%M"


@dataclass
class SensorBundle:
    minutes: list[tuple[datetime, frozenset[str]]] = field(default_factory=list)   # sorted, local time
    labels: tuple[str, ...] = ()        # the labels a user could report (the tools' vocabulary)
    timezone: str = ""
    question: str = ""
    options: dict[str, str] = field(default_factory=dict)
    kind: str = "sensor"

    def label(self, name: str) -> str:
        """The vocabulary label for a name, case- and spacing-insensitive ("Watching TV", "watching_tv")."""
        key = re.sub(r"[^a-z]", "", name.lower())
        for label in self.labels:
            if re.sub(r"[^a-z]", "", label.lower()) == key:
                return label
        raise ValueError(f"unknown label {name!r}; labels: {', '.join(self.labels)}")

    def between(self, start: datetime, end: datetime) -> list[tuple[datetime, frozenset[str]]]:
        """Records with start <= time <= end."""
        return [(t, ls) for t, ls in self.minutes if start <= t <= end]


def is_sensor(data: Any) -> bool:
    return getattr(data, "kind", None) == "sensor"


def parse_time(text: str, end: bool = False) -> datetime:
    """'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD' (the whole day: 00:00, or 23:59 for an end)."""
    text = text.strip().replace("T", " ")
    try:
        return datetime.strptime(text[:16], TIME_FORMAT)
    except ValueError:
        day = date.fromisoformat(text[:10])
        return datetime.combine(day, datetime.min.time()) + (timedelta(hours=23, minutes=59) if end else timedelta())


def bundle_from_json(data: dict[str, Any] | str, question_text: str = "") -> SensorBundle:
    data = json.loads(data) if isinstance(data, str) else data
    parsed = parse_wearable_input(question_text) if question_text else None
    return SensorBundle(
        minutes=sorted((datetime.strptime(t, TIME_FORMAT), frozenset(ls)) for t, ls in data.get("minutes") or []),
        labels=tuple(data.get("labels") or ()), timezone=data.get("timezone", ""),
        question=parsed.question if parsed else "", options=parsed.options if parsed else {})


def describe_data(b: SensorBundle) -> str:
    """The records described, not listed (the tools read them)."""
    if not b.minutes:
        return "No sensor records."
    per_day = Counter(t.date() for t, _ in b.minutes)
    days = ", ".join(f"{d} ({d:%a}) {n} min" for d, n in sorted(per_day.items()))
    return "\n".join([
        f"Minute records in local time{f' ({b.timezone})' if b.timezone else ''}, from "
        f"{b.minutes[0][0]:%Y-%m-%d %H:%M} to {b.minutes[-1][0]:%Y-%m-%d %H:%M}; minutes without a record are "
        "missing (the phone was not recording).",
        f"Recorded minutes per day: {days}.",
        "Each record lists the activity and context labels the user reported for that minute; a label not listed "
        "was not reported for it.",
        # which labels this user ever reported is not listed: it would answer "did I ever ..." without measuring
        "Labels (pass these names to the tools): " + ", ".join(b.labels) + ".",
        "The records themselves are not shown here: read them with the tools.",
    ])


def render_input(question_text: str, b: SensorBundle) -> str:
    """The question text with the data description inserted before its === QUESTION === section."""
    block = "=== SENSOR DATA ===\n" + describe_data(b) + "\n\n"
    at = question_text.find("=== QUESTION")
    return question_text[:at] + block + question_text[at:] if at >= 0 else block + question_text
