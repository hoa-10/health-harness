"""Step 1 of the vague-question benchmark: the 200 WearableQA users as standalone timelines.

Every WearableQA question embeds one user's data (profile, up to 500 daily rows, blood panel,
sometimes the cohort reference). This script merges all questions of a user into one record:

    data/wearable_users/
      daily.parquet          user_id, date, one column per metric (null = not recorded that day)
      daily_csv/user_NNN.csv the same, one file per user, for reading
      users.jsonl            per user: profile, blood panels over time, coverage, source questions
      cohort_reference.json  population percentiles (identical for every question that has them)
      README.md              what is in it, how it was built, the checks it passed

A user is the number k in the question id: `pop_user_k_...` and `Lit_user_k_...` are the same
person (same profile, identical values on every shared day). Different questions show different
subsets of metrics (some hide a metric on purpose), so a day's record is the union of what every
question shows; the build fails if two questions ever disagree on a value. The blood panel
changes over time (several draws per user); each question shows the draw valid at its date, so
panels are kept as a list with the first and last data date they were seen at; the draw date
itself is not in the data.

    uv run --no-project --python 3.13 --with pyarrow python scripts/build_user_timelines.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsh_py.wearable.data import METRICS, parse_wearable_input, resolve_metric  # noqa: E402

SOURCE = ROOT / "data" / "wearableqa_test.parquet"
OUT = ROOT / "data" / "wearable_users"
ID = re.compile(r"^(pop|Lit)_user_(\d+)_(\d{4}-\d{2}-\d{2})(?:_\d+)?$")
SECTION = re.compile(r"^=== (.+?) ===\s*$", re.M)
DAY = re.compile(r"^\s*(\d{4}-\d{2}-\d{2}):\s*(.*)$")
COLUMNS = list(METRICS)


def sections(text: str) -> dict[str, str]:
    heads = list(SECTION.finditer(text))
    return {m.group(1).split("(")[0].strip().upper(): text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
            for i, m in enumerate(heads)}


def number(text: str) -> float | None:
    """A value as written; 'nan' / '-' / '' mean not recorded. Anything else unreadable is an error."""
    t = text.strip()
    if t.lower() in ("nan", "", "-", "none"):
        return None
    return float(t)


def parse(text: str) -> dict:
    """Strict parse of one question: unknown metric names or unreadable values raise."""
    s = sections(text)
    profile = s.get("USER PROFILE", "").strip()
    days: dict[str, dict[str, float]] = {}
    missing_values = 0
    for line in s.get("SENSOR DATA", "").splitlines():
        if not line.strip() or line.strip() == "(no wearable time-series available)":   # blood-only questions
            continue
        m = DAY.match(line)
        if not m:
            raise ValueError(f"unreadable sensor line: {line[:80]!r}")
        row = days.setdefault(m.group(1), {})
        for pair in m.group(2).split(","):
            name, _, raw = pair.partition("=")
            value = number(raw)
            if value is None:
                missing_values += 1
                continue
            row[resolve_metric(name.strip())] = value          # raises on an unknown metric name
    blood = {k: float(v) for k, v in re.findall(r"([A-Za-z0-9_]+):\s*([-0-9.]+)", s.get("BLOOD BIOMARKER PANEL", ""))}
    cohort = {}
    for line in s.get("COHORT REFERENCE", "").splitlines():
        if m := re.match(r"\s*([a-z0-9_]+):\s*(.*)$", line):
            cohort[resolve_metric(m.group(1))] = {k: float(v) for k, v in re.findall(r"(_?[a-z0-9]+)=([-0-9.]+)", m.group(2))}
    return {"profile": profile, "days": days, "blood": blood, "cohort": cohort, "missing_values": missing_values}


def profile_dict(text: str) -> dict:
    out = {}
    for part in text.split(","):
        k, _, v = part.partition(":")
        v = v.strip()
        out[k.strip().lower()] = float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v) else v
    return out


def main() -> None:
    rows = pq.read_table(SOURCE).to_pylist()
    problems: list[str] = []
    users: dict[int, dict] = defaultdict(lambda: {"questions": [], "profiles": set(), "days": defaultdict(dict),
                                                  "panels": {}, "sources": set()})
    cohort_versions: set[str] = set()
    missing_values = 0
    parsed_by_id: dict[str, dict] = {}

    # 1. parse every question and merge it into its user
    for r in rows:
        m = ID.match(r["id"])
        if not m:
            raise SystemExit(f"unexpected question id {r['id']!r}")
        uid = int(m.group(2))
        p = parse(r["question"])
        parsed_by_id[r["id"]] = p
        missing_values += p["missing_values"]
        u = users[uid]
        u["questions"].append(r["id"])
        u["sources"].add(m.group(1))
        u["profiles"].add(p["profile"])
        for d, vals in p["days"].items():
            day = u["days"][d]
            for metric, v in vals.items():
                if metric in day and day[metric] != v:
                    problems.append(f"user {uid} {d} {metric}: {day[metric]} vs {v} ({r['id']})")
                day[metric] = v
        if p["cohort"]:
            cohort_versions.add(json.dumps(p["cohort"], sort_keys=True))
        if p["blood"]:
            last = max(p["days"]) if p["days"] else m.group(3)    # the question's data date
            key = json.dumps(p["blood"], sort_keys=True)
            panel = u["panels"].setdefault(key, {"values": p["blood"], "seen_from": last, "seen_to": last, "questions": 0})
            panel["seen_from"], panel["seen_to"] = min(panel["seen_from"], last), max(panel["seen_to"], last)
            panel["questions"] += 1

    # 2. checks that must hold for the merge to be correct
    if problems:
        raise SystemExit("conflicting values:\n" + "\n".join(problems[:20]))
    if len(users) != 200:
        problems.append(f"expected 200 users, got {len(users)}")
    for uid, u in users.items():
        if len(u["profiles"]) != 1:
            problems.append(f"user {uid}: {len(u['profiles'])} different profiles")
    if len(cohort_versions) > 1:
        problems.append(f"{len(cohort_versions)} different cohort references")
    # round trip: every question's own rows are reproduced exactly by its user's merged timeline
    for r in rows:
        uid, p = int(ID.match(r["id"]).group(2)), parsed_by_id[r["id"]]
        merged = users[uid]["days"]
        for d, vals in p["days"].items():
            if any(merged[d].get(k) != v for k, v in vals.items()):
                problems.append(f"round trip failed for {r['id']} on {d}")
                break
    # the harness parser reads the same values (so the tools will see the same data)
    for r in rows:
        b = parse_wearable_input(r["question"])
        ours = {(d, k): v for d, vals in parsed_by_id[r["id"]]["days"].items() for k, v in vals.items()}
        theirs = {(str(d), k): v for k, series in b.values.items() for d, v in series.items()}
        if ours != theirs:
            problems.append(f"harness parser disagrees on {r['id']}")
    # each question's blood panel is the one its user had at that date: never two panels on one date
    for uid, u in users.items():
        spans = sorted((p["seen_from"], p["seen_to"]) for p in u["panels"].values())
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            if b0 <= a1:
                problems.append(f"user {uid}: blood panels overlap in time ({a0}..{a1} and {b0}..{b1})")
    if problems:
        raise SystemExit("checks failed:\n" + "\n".join(problems[:30]))

    # 3. write the dataset
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "daily_csv").mkdir(exist_ok=True)
    table = {"user_id": [], "date": [], **{c: [] for c in COLUMNS}}
    meta = []
    for uid in sorted(users):
        u = users[uid]
        dates = sorted(u["days"])
        with open(OUT / "daily_csv" / f"user_{uid:03d}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", *COLUMNS])
            for d in dates:
                vals = u["days"][d]
                w.writerow([d, *("" if c not in vals else f"{vals[c]:g}" for c in COLUMNS)])
                table["user_id"].append(uid)
                table["date"].append(date.fromisoformat(d))
                for c in COLUMNS:
                    table[c].append(vals.get(c))
        first, last = (date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])) if dates else (None, None)
        meta.append({
            "user_id": uid,
            "profile": profile_dict(next(iter(u["profiles"]))),
            "first_date": dates[0] if dates else None,
            "last_date": dates[-1] if dates else None,
            "calendar_days": (last - first).days + 1 if dates else 0,
            "recorded_days": len(dates),
            "days_per_metric": {c: sum(c in u["days"][d] for d in dates) for c in COLUMNS},
            "blood_panels": sorted(u["panels"].values(), key=lambda p: p["seen_from"]),
            "question_sources": sorted(u["sources"]),
            "n_questions": len(u["questions"]),
            "question_ids": sorted(u["questions"]),
        })
    schema = pa.schema([("user_id", pa.int32()), ("date", pa.date32()), *((c, pa.float64()) for c in COLUMNS)])
    pq.write_table(pa.table(table, schema=schema), OUT / "daily.parquet")
    with open(OUT / "users.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    if cohort_versions:
        (OUT / "cohort_reference.json").write_text(json.dumps(json.loads(next(iter(cohort_versions))), indent=1),
                                                   encoding="utf-8")

    # 4. summary (also written into README.md)
    days = sorted(m["recorded_days"] for m in meta)
    span = sorted(m["calendar_days"] for m in meta)
    panels = sorted(len(m["blood_panels"]) for m in meta)
    cover = {c: sum(m["days_per_metric"][c] for m in meta) for c in COLUMNS}
    total = sum(days)
    stats = [
        f"- source: {len(rows)} questions ({sum(r['id'].startswith('pop') for r in rows)} pop, "
        f"{sum(r['id'].startswith('Lit') for r in rows)} Lit), {len(users)} users",
        f"- daily rows: {total} (per user: min {days[0]}, median {days[len(days) // 2]}, max {days[-1]}); "
        f"calendar span per user: min {span[0]}, median {span[len(span) // 2]}, max {span[-1]} days",
        f"- blood panels per user: min {panels[0]}, median {panels[len(panels) // 2]}, max {panels[-1]}; "
        f"users without any panel: {sum(p == 0 for p in panels)}",
        f"- values written as missing ('nan') in the source: {missing_values}",
        "- share of daily rows that have each metric: "
        + ", ".join(f"{c} {100 * cover[c] / total:.0f}%" for c in COLUMNS),
    ]
    checks = [
        "no two questions of a user disagree on any (day, metric) value",
        "pop_user_k and Lit_user_k merged as one user; every user has exactly one profile",
        "every question's daily rows are reproduced exactly by its user's merged timeline (round trip)",
        "the harness parser (dsh_py.wearable.parse_wearable_input) reads the same values from every question",
        "blood panels of a user never overlap in time (one panel per date)",
        f"cohort reference identical in all {sum(bool(p['cohort']) for p in parsed_by_id.values())} questions that have it",
    ]
    readme = (Path(__file__).read_text(encoding="utf-8").split('"""')[1].strip() + "\n\n## Summary\n\n"
              + "\n".join(stats) + "\n\n## Checks passed\n\n" + "\n".join(f"- {c}" for c in checks)
              + "\n\n## Caveats\n\n"
              "- Only days that appear in at least one question exist; a user's span can have gaps between the "
              "periods different questions cover.\n"
              "- Blood panels: `seen_from` / `seen_to` are the data dates of the first and last question showing that "
              "panel, not the draw date.\n"
              "- Profile is one fixed record per user (age is not updated over the years of data).\n"
              "- Values are copied as the source writes them. Source quirks kept as is: `bed_time_std = 0` mostly on "
              "nights without any sleep record (likely a placeholder, not a perfectly regular bedtime); "
              "`exercise_count = 0` is written on almost every day, so it does not mean the device was worn.\n")
    (OUT / "README.md").write_text("# WearableQA users as timelines\n\n" + readme, encoding="utf-8")
    print("\n".join(stats))
    print("checks passed:\n  " + "\n  ".join(checks))
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
