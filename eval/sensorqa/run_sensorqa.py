"""The harness and two direct-LLM baselines on SensorQA-MC (data/sensorqa_mc.jsonl, see build_mc.py).

    .venv/Scripts/python eval/sensorqa/run_sensorqa.py --limit 4 --protocol full --results sqa_full.jsonl
    .venv/Scripts/python eval/sensorqa/run_sensorqa.py --mode direct --results sqa_direct.jsonl
    .venv/Scripts/python eval/sensorqa/run_sensorqa.py --mode nodata --results sqa_nodata.jsonl

--mode harness (default): each question gets the user's whole ExtraSensory recording as minute records (local time,
the labels the user reported) through the sensor tools, and the question text with its time frame and options; the
agent's clock is set to the end of the question's day (daily charts) or of the recording (weekly), so "today" /
"this week" mean what they meant on the chart.
--mode direct: one model call, no tools; the same recording written into the prompt as each label's runs per day
(reported minutes joined across gaps <= 5 min, with their minutes), the whole recording (<= ~9k tokens).
--mode nodata: one model call with the question and options only (how far the wording alone goes).
The direct modes use eval_e2e's settings: temperature 0, the same answer instruction, and a short follow-up asking
for the answer line when the reply ran out of tokens. Questions are taken kinds interleaved, so a prefix stays
balanced. Rerunning resumes. Env as eval_e2e: E2E_PROVIDER (default local), E2E_TEMPERATURE.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from dsh_py.llm.base import LlmRequest  # noqa: E402
from dsh_py.llm.deepseek_adapter import DeepSeekAdapter  # noqa: E402
from dsh_py.runner import provider_by_name, run_task  # noqa: E402
from dsh_py.sensor import bundle_from_json, render_input  # noqa: E402
from eval.end2end.eval_e2e import (DEFAULT_TEMPERATURE, DIRECT_SUFFIX, EXTRACT, OUTPUT_TOKENS,  # noqa: E402
                                   TRANSPORT_ERRORS, InfraError, ablation_config, is_provider_exhaustion, load_env,
                                   parse_letter, question_workspace, save, server_up, temperature_setting, wilson)
from sensorqa_data import LABELS, TZ, episodes, load_user  # noqa: E402

DATA = ROOT / "data" / "sensorqa_mc.jsonl"
RESULTS = ROOT / "results" / "sensorqa"


def load_questions() -> list[dict]:
    """Every question, kinds interleaved (each kind shuffled with a fixed seed)."""
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_kind[row["kind"]].append(row)
    for kind, rows in by_kind.items():
        random.Random(f"{kind}-0").shuffle(rows)
    kinds, out = sorted(by_kind), []
    for i in range(max(len(v) for v in by_kind.values())):
        out += [by_kind[k][i] for k in kinds if i < len(by_kind[k])]
    return out


def sensor_data(user: str) -> dict:
    """The user's whole recording: one [local time, reported labels] per recorded minute."""
    df = load_user(user)
    labels = list(LABELS)
    reported = (df[labels] == 1).to_numpy()
    minutes = [[t, [labels[j] for j in row.nonzero()[0]]]
               for t, row in zip(df["time"].dt.strftime("%Y-%m-%d %H:%M"), reported)]
    return {"kind": "sensor", "timezone": TZ, "labels": labels, "minutes": minutes}


def clock(row: dict, data: dict) -> datetime:
    day = row["date"] or data["minutes"][-1][0][:10]
    return datetime.fromisoformat(f"{day} 23:59")


async def run_one(row: dict, provider, protocol: str, workspace: Path, inner_parallel: int = 1) -> dict:
    t = time.time()
    data = sensor_data(row["user"])
    res = await run_task(row["question"], data=data, provider=provider, workspace=str(workspace),
                         config=ablation_config(protocol, max_parallel=inner_parallel), now=clock(row, data))
    s = res.state
    problems = [s.failure or ""] + [p for n in s.nodes.values() for p in n.problems]
    if exhausted := next((p for p in problems if is_provider_exhaustion(p)), None):
        raise InfraError(exhausted)
    if s.failure and (any(e in s.failure for e in TRANSPORT_ERRORS) or not await server_up(provider)):
        raise InfraError(s.failure)
    choice = parse_letter(s.answer, "".join(row["options"])) if s.answer else None
    return {"id": row["id"], "kind": row["kind"], "split": row["split"], "scope": row["scope"],
            "n_options": len(row["options"]), "truth": row["answer"], "choice": choice,
            "correct": choice == row["answer"], "protocol": protocol, "agent_mode": s.mode,
            "seconds": round(time.time() - t, 1), "llm_calls": s.budget.llm_calls, "usage": s.budget.usage,
            "tools": [x for n in s.nodes.values() for x in n.tools],
            "plan": [(n["id"], n["agent"]) for n in s.plan.nodes] or None,
            "failure": s.failure, "answer": s.answer[-3000:]}


def runs_text(user: str) -> str:
    """The whole recording as each label's runs per local day: '08:00-09:10 sitting (65 min)', in time order."""
    df = load_user(user)
    lines = []
    for day, g in df.groupby("date"):
        parts = []
        for label in LABELS:
            for s, e in episodes(g, label):
                n = int(((g["time"] >= s) & (g["time"] <= e) & (g[label] == 1)).sum())
                parts.append((s, f"{s:%H:%M}-{e:%H:%M} {label} ({n} min)"))
        lines.append(f"{day} ({pd_day(day)}), {len(g)} recorded minutes: " + "; ".join(p for _, p in sorted(parts)))
    return "\n".join(lines)


def pd_day(day: str) -> str:
    return datetime.fromisoformat(day).strftime("%a")


async def run_direct(row: dict, provider, with_data: bool) -> dict:
    """One call: the question (and, with_data, the recording written out), then the answer line."""
    t = time.time()
    data = sensor_data(row["user"])
    prompt = render_input(row["question"], bundle_from_json(data, row["question"])) if with_data else row["question"]
    if with_data:   # the description says the records are read with tools: here they are written out instead
        prompt = prompt.replace("The records themselves are not shown here: read them with the tools.",
                                "Each label's runs per day (reported minutes joined across gaps of up to 5 minutes):\n"
                                + runs_text(row["user"]))
    prompt += DIRECT_SUFFIX
    adapter = DeepSeekAdapter(api_key=provider.api_key, base_url=provider.base_url, timeout=provider.timeout,
                              extra_body=provider.extra_body)
    text_of = lambda r: "".join(b.get("text", "") for b in r.message.get("content", [])  # noqa: E731
                                if isinstance(b, dict) and b.get("type") == "text")
    user = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    try:
        resp = await adapter.complete(LlmRequest(model=provider.models["medium"], temperature=0,
                                                 max_tokens=OUTPUT_TOKENS, messages=user, tools=[],
                                                 signal=asyncio.Event()))
    except Exception as e:  # noqa: BLE001
        message = f"{type(e).__name__}: {e}"
        if is_provider_exhaustion(message) or any(x in message for x in TRANSPORT_ERRORS) or not await server_up(provider):
            raise InfraError(message) from e   # the server failed: not an answer, retried on the next run
        return {"choice": None, "failure": message[:500], "seconds": round(time.time() - t, 1)}
    text, extracted = text_of(resp), False
    options = "".join(row["options"])
    if parse_letter(text, options) is None and text.strip():
        try:
            resp2 = await adapter.complete(LlmRequest(
                model=provider.models["medium"], temperature=0, max_tokens=10, tools=[], signal=asyncio.Event(),
                messages=[*user, {"role": "assistant", "content": [{"type": "text", "text": text}]},
                          {"role": "user", "content": [{"type": "text", "text": EXTRACT}]}]))
            text, extracted = text + "\n" + text_of(resp2), True
        except Exception:  # noqa: BLE001 - keep the unanswered reply
            pass
    return {"choice": parse_letter(text, options), "extracted": extracted, "prompt_chars": len(prompt),
            "seconds": round(time.time() - t, 1), "failure": None, "answer": text[-3000:]}


def report(rows: list[dict], name: str) -> str:
    out = [f"SensorQA-MC {name}"]
    n, k = len(rows), sum(r["correct"] for r in rows)
    if not n:
        return out[0] + ": no results"
    lo, hi = wilson(k, n)
    chance = sum(1 / r["n_options"] for r in rows) / n
    out.append(f"accuracy {k}/{n} = {k / n:.1%} (95% CI {lo:.1%}-{hi:.1%}), chance {chance:.1%}; "
               f"unparsed {sum(r['choice'] is None for r in rows)}, mean {sum(r['seconds'] for r in rows) / n:.0f}s")
    for key in ("kind", "split", "scope", "agent_mode"):
        groups = defaultdict(list)
        for r in rows:
            groups[str(r.get(key))].append(r)
        out.append(f"by {key}:")
        for g, items in sorted(groups.items()):
            gk = sum(x["correct"] for x in items)
            glo, ghi = wilson(gk, len(items))
            out.append(f"  {g:18}{gk:>5}/{len(items):<5}{gk / len(items):>6.0%}  [{glo:.0%}-{ghi:.0%}]  "
                       f"chance {sum(1 / x['n_options'] for x in items) / len(items):.0%}")
    return "\n".join(out)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N questions (kinds interleaved; 0 = all)")
    ap.add_argument("--ids", help="comma-separated question ids")
    ap.add_argument("--mode", default="harness", choices=("harness", "direct", "nodata"))
    ap.add_argument("--protocol", default="full", choices=("full", "single", "force_plan", "no_verify"))
    ap.add_argument("--results", default="sqa_full.jsonl")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--inner-parallel", type=int, default=1, help="parallel worker calls inside one question")
    args = ap.parse_args()
    load_env()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = load_questions()
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids.split(","))]
    elif args.limit:
        rows = rows[:args.limit]
    path = RESULTS / args.results
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"]: json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()} if path.exists() else {}
    todo = [r for r in rows if r["id"] not in done]
    provider = replace(provider_by_name(os.environ.get("E2E_PROVIDER", "local")),
                       temperature=temperature_setting(os.environ.get("E2E_TEMPERATURE", DEFAULT_TEMPERATURE)))
    print(f"SensorQA-MC | {args.mode if args.mode != "harness" else args.protocol} | {provider.models['medium']} | {len(todo)} to run, {len(done)} done",
          flush=True)
    if todo and not await server_up(provider):
        sys.exit(f"model server is not reachable at {provider.base_url}")
    queue: asyncio.Queue = asyncio.Queue()
    for r in todo:
        queue.put_nowait(r)
    count = 0

    async def worker() -> None:
        nonlocal count
        while not queue.empty():
            row = queue.get_nowait()
            try:
                if args.mode == "harness":
                    rec = await run_one(row, provider, args.protocol,
                                        question_workspace(RESULTS / "work", row["id"], args.protocol), args.inner_parallel)
                else:
                    rec = {"id": row["id"], "kind": row["kind"], "split": row["split"], "scope": row["scope"],
                           "n_options": len(row["options"]), "truth": row["answer"], "protocol": args.mode,
                           **await run_direct(row, provider, with_data=args.mode == "direct")}
                    rec["correct"] = rec["choice"] == row["answer"]
            except InfraError as e:
                print(f"{row['id']}: server problem, not saved: {str(e)[:160]}", flush=True)
                continue
            except Exception as e:  # noqa: BLE001 - a harness crash is a wrong answer, kept for analysis
                rec = {"id": row["id"], "kind": row["kind"], "split": row["split"], "scope": row["scope"],
                       "n_options": len(row["options"]), "truth": row["answer"], "choice": None, "correct": False,
                       "protocol": args.protocol, "seconds": 0, "failure": f"crash: {type(e).__name__}: {e}"[:500]}
            save(path, rec)
            done[row["id"]] = rec
            count += 1
            print(f"[{count}/{len(todo)}] {row['id']} {row['kind']:16} choice={rec['choice']} truth={row['answer']} "
                  f"{'OK' if rec['correct'] else 'wrong'} {rec['seconds']}s {rec.get('llm_calls')} calls "
                  f"{rec.get('agent_mode') or ''} {(rec.get('failure') or '')[:120]}", flush=True)

    await asyncio.gather(*(worker() for _ in range(max(1, args.workers))))
    ids = {r["id"] for r in rows}
    text = report([r for r in done.values() if r["id"] in ids], f"{args.mode if args.mode != 'harness' else args.protocol} ({provider.models['medium']})")
    path.with_name(path.stem + "_report.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    asyncio.run(main())
