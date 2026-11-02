"""Split each WearableQA prompt into its data (as JSON), its question (with options) and its answer.

    python scripts/split_wearableqa.py   # data/wearableqa_test.parquet -> data/wearableqa_split.parquet

data:     JSON {"profile": {...}, "daily": [{"date": ..., <metric id>: value, ...}], "blood": {...},
          "cohort": {<metric id>: {"p10": ..}}}; a section the prompt does not give is null
question: the opening instruction line + the QUESTION and OPTIONS sections, as text
answer:   the correct letter
id and the benchmark labels are kept so results can still be joined and grouped.
Every value of the prompt's data sections is checked to be in the JSON (nothing dropped or changed).
"""
import json
import math
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dsh_py.wearable.data import bundle_to_json, parse_wearable_input

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "wearableqa_test.parquet", ROOT / "data" / "wearableqa_split.parquet"
LABELS = ("category", "reasoning_group", "signal", "grounding")


def to_json(prompt: str) -> dict:
    return bundle_to_json(parse_wearable_input(prompt))


def numbers(text: str) -> list[float]:
    return sorted(float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", text))


def json_numbers(data: dict) -> list[float]:
    out = []
    for part in (data["profile"], data["blood"]):
        out += [v for v in (part or {}).values() if isinstance(v, (int, float))]
    for row in data["daily"] or []:
        out += [v for k, v in row.items() if k != "date"]
    for refs in (data["cohort"] or {}).values():
        out += list(refs.values())
    return sorted(float(v) for v in out)


def check(prompt: str, data: dict) -> None:
    """Every number written in the data sections (dates and percentile names aside) is in the JSON."""
    body = prompt[prompt.index("=== USER PROFILE ==="):prompt.index("=== QUESTION ===")]
    body = re.sub(r"(?m)^=== .* ===$", "", body)
    body = re.sub(r"\d{4}-\d{2}-\d{2}", "", body)              # the dates are the daily keys
    body = re.sub(r"\b_?(?:p\d+|min|max)=", "=", body)         # percentile names, not values
    body = re.sub(r"\([^)]*\)", "", body)                       # unit notes such as Bedtime Std(min)
    body = re.sub(r"\b(?:hgba1c|tsh|hb|hct|fe|d|cor)\b", "", body)
    want = [x for x in numbers(body) if not math.isnan(x)]
    got = json_numbers(data)
    assert want == got, (len(want), len(got))


def main() -> None:
    rows = pq.read_table(SRC).to_pylist()
    out = {k: [] for k in ("id", "data", "question", "answer", *LABELS)}
    for r in rows:
        prompt = r["question"]
        data = to_json(prompt)
        check(prompt, data)
        start, end = prompt.index("=== USER PROFILE ==="), prompt.index("=== QUESTION ===")
        question = (prompt[:start] + prompt[end:]).strip()
        for k, v in zip(("id", "data", "question", "answer"),
                        (r["id"], json.dumps(data, ensure_ascii=False), question, r["answer"])):
            out[k].append(v)
        for k in LABELS:
            out[k].append(r[k])
    pq.write_table(pa.table(out), OUT, compression="zstd")
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
