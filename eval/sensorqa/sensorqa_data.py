"""SensorQA (Reichman et al., SenSys'25) over ExtraSensory (Vaizman et al., 2017): data access shared by the label
check, the multiple-choice builder and the agent tools.

- ExtraSensory per-user files (<uuid>.features_labels.csv.gz): one row per recorded minute, UTC timestamps, 225
  sensor features and 51 self-reported labels (1 = reported, 0 = reported absent, NaN = not reported).
- Times are converted to America/Los_Angeles: the SensorQA charts (and so the answers) use local time.
- A question's window: its chart. `<topic>_usr<N>_daily_<YYYY-MM-DD>-<Day>.png` is that local date;
  `<topic>_usr<N>_weekly.png` is the user's whole recording (a few days), shown by day of the week.
- A chart shows one topic's labels (TOPIC_LABELS, from SensorChat's candidate_labels); the answers are read off it.
Paths: SENSORQA_DIR (default ~/Desktop/data/sensorqa), EXTRASENSORY_DIR (default ~/Desktop/data/extrasensory).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

SENSORQA_DIR = Path(os.environ.get("SENSORQA_DIR", Path.home() / "Desktop" / "data" / "sensorqa"))
EXTRASENSORY_DIR = Path(os.environ.get("EXTRASENSORY_DIR", Path.home() / "Desktop" / "data" / "extrasensory"))
TZ = "America/Los_Angeles"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# chart label (as SensorQA names it) -> ExtraSensory label column(s); several columns = any of them
LABELS: dict[str, tuple[str, ...]] = {
    "lying down": ("LYING_DOWN",), "sitting": ("SITTING",), "standing": ("OR_standing",),
    "walking": ("FIX_walking",), "running": ("FIX_running",), "bicycling": ("BICYCLING",),
    "sleeping": ("SLEEPING",), "exercising": ("OR_exercise",), "eating": ("EATING",), "cooking": ("COOKING",),
    "cleaning": ("CLEANING",), "grooming": ("GROOMING",), "in toilet": ("TOILET",),
    "bathing or showering": ("BATHING_-_SHOWER",), "talking": ("TALKING",), "with friends": ("WITH_FRIENDS",),
    "with co-workers": ("WITH_CO-WORKERS",), "in a meeting": ("IN_A_MEETING",),
    "doing computer work": ("COMPUTER_WORK",), "doing lab work": ("LAB_WORK",), "in class": ("IN_CLASS",),
    "watching TV": ("WATCHING_TV",), "surfing the internet": ("SURFING_THE_INTERNET",),
    "phone in hand": ("PHONE_IN_HAND",), "indoors": ("OR_indoors",), "outside": ("OR_outside",),
    "at home": ("LOC_home",), "at main workplace": ("LOC_main_workplace",), "at school": ("AT_SCHOOL",),
    "on a vehicle": ("IN_A_CAR", "ON_A_BUS", "DRIVE_-_I_M_THE_DRIVER", "DRIVE_-_I_M_A_PASSENGER"),
}
TOPIC_LABELS: dict[str, tuple[str, ...]] = {
    "main_activity": ("lying down", "sitting", "standing", "walking", "bicycling"),
    "location": ("indoors", "outside", "at home", "at main workplace", "at school", "in class"),
    "commute": ("on a vehicle", "walking", "outside", "at home"),
    "social": ("talking", "with friends", "with co-workers"),
    "eat": ("cooking", "eating", "cleaning"),
    "work": ("sitting", "standing", "in a meeting", "doing computer work", "doing lab work", "in class", "at school",
             "at main workplace"),
    "wlb": ("in a meeting", "doing computer work", "doing lab work", "at main workplace", "at school", "watching TV",
            "surfing the internet", "at home"),
    "dietary": ("walking", "bicycling", "eating", "exercising"),
    "electronics": ("watching TV", "surfing the internet", "phone in hand", "doing computer work"),
    "clean": ("cleaning", "cooking", "grooming"),
    "student": ("in class", "doing lab work", "doing computer work", "at school"),
    "basic_needs": ("sleeping", "eating", "in toilet", "grooming", "bathing or showering"),
    "excercise": ("exercising", "walking", "bicycling"),
    "sleep_2": ("at home", "lying down", "sleeping"),
}


# how questions and answers name a label (regexes, matched case-insensitively on word starts)
SYNONYMS: dict[str, str] = {
    "lying down": r"lying|lay(ing)? down|lie down|lain", "sitting": r"sit|sat\b", "standing": r"stand|stood",
    "walking": r"walk", "running": r"\bran\b|running|\brun\b", "bicycling": r"bicycl|bik|cycl",
    "sleeping": r"sleep|slept", "exercising": r"exercis|work(ed|ing)? out", "eating": r"\beat|\bate\b|meal",
    "cooking": r"cook", "cleaning": r"clean", "grooming": r"groom", "in toilet": r"toilet|bathroom",
    "bathing or showering": r"bath|shower", "talking": r"talk", "with friends": r"friend",
    "with co-workers": r"co-?worker|colleague", "in a meeting": r"meeting", "doing computer work": r"computer",
    "doing lab work": r"\blab\b", "in class": r"\bclass", "watching TV": r"\btv\b|television",
    "surfing the internet": r"internet|surf", "phone in hand": r"phone", "indoors": r"indoor|inside",
    "outside": r"outside|outdoor", "at home": r"\bhome", "at main workplace": r"workplace|at work\b|office",
    "at school": r"school", "on a vehicle": r"vehicle|\bcar\b|\bbus\b|driv",
}


def mentioned_labels(text: str, topic: str) -> list[str]:
    """The chart topic's labels that the text names, in the order they appear."""
    found = []
    for label in TOPIC_LABELS.get(topic, LABELS):
        m = re.search(SYNONYMS[label], text, re.I)
        if m:
            found.append((m.start(), label))
    return [label for _, label in sorted(found)]


def chart(record: dict) -> dict:
    """topic, scope (daily/weekly) and local date (daily) from the record's oracle chart name."""
    name = record["images"][0].split("/")[-1]
    m = re.match(r"(?P<topic>.+?)_usr\d+_(?P<scope>daily|weekly)(?:_(?P<date>\d{4}-\d{2}-\d{2}))?", name)
    if not m:
        raise ValueError(f"unexpected chart name {name}")
    return {"topic": m["topic"], "scope": m["scope"], "date": m["date"]}


@lru_cache(maxsize=None)   # 60 users, a few MB each
def load_user(uuid: str) -> pd.DataFrame:
    """One row per recorded minute: `time` (local), `date`, `weekday`, and one 0/1/NaN column per chart label."""
    raw = pd.read_csv(EXTRASENSORY_DIR / f"{uuid}.features_labels.csv.gz",
                      usecols=lambda c: c == "timestamp" or c.startswith("label:"))
    raw.columns = [c.removeprefix("label:") for c in raw.columns]
    out = pd.DataFrame({"time": pd.to_datetime(raw["timestamp"], unit="s", utc=True).dt.tz_convert(TZ)})
    out["date"] = out["time"].dt.strftime("%Y-%m-%d")
    out["weekday"] = out["time"].dt.day_name()
    for label, cols in LABELS.items():
        present = [raw[c] for c in cols if c in raw]
        # any of the columns reported 1 -> 1; else any reported 0 -> 0; else NaN (not reported)
        out[label] = pd.concat(present, axis=1).max(axis=1) if present else float("nan")
    return out.sort_values("time").reset_index(drop=True)


def window(record: dict) -> pd.DataFrame:
    """The minutes the question's chart covers."""
    c, df = chart(record), load_user(record["user"])
    return df[df["date"] == c["date"]] if c["scope"] == "daily" else df


def minutes(df: pd.DataFrame, label: str) -> int:
    return int((df[label] == 1).sum())


def episodes(df: pd.DataFrame, label: str, gap_min: int = 5) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Runs of reported minutes, joined across gaps of at most gap_min minutes."""
    t = df.loc[df[label] == 1, "time"]
    runs: list[list] = []
    for x in t:
        if runs and (x - runs[-1][1]).total_seconds() <= gap_min * 60:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    return [(a, b) for a, b in runs]
