"""Run the harness on all 4,084 WearableQA items.

Normal use has no command-line arguments::

    python scripts/run_harness.py                          # model served by llama-server (default)
    HARNESS_PROVIDER=itera python scripts/run_harness.py   # Qwen3.8-27B on IteraCompute

Configuration is read from ``.env`` and the process environment:
``HARNESS_PROVIDER`` (local | itera), ``HARNESS_WORKERS`` (questions in parallel; default 1 for a local
server, 4 for IteraCompute), ``HARNESS_LIMIT`` (run only the first N questions; 0 = all), ``HARNESS_PROTOCOL`` (full | single | force_plan | no_verify), ``E2E_TEMPERATURE``,
and the provider's own keys (``LOCAL_LLM_BASE_URL``, ``LOCAL_LLM_MODEL``, ``ITERACOMPUTE_API_KEY``, ...).
The lead agent plans each question as a DAG. Results go to results/wearableqa/harness_wearableqa_<provider>_lead.jsonl (+ _report.txt); rerunning
resumes, skipping finished questions.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVERY_QUESTION = 100_000   # per category: larger than any category, so every question runs


def eval_args() -> list[str]:
    provider = os.environ.get("HARNESS_PROVIDER", "local")
    workers = os.environ.get("HARNESS_WORKERS", "1" if provider == "local" else "4")
    limit = os.environ.get("HARNESS_LIMIT", "0")   # e.g. 400: the first 400 of the category-interleaved sample
    suffix = f"_{limit}" if limit != "0" else ""
    results = (ROOT / "results" / "wearableqa" / f"harness_wearableqa_{provider}_lead{suffix}.jsonl").as_posix()
    return ["--results", results, "--per-category", str(EVERY_QUESTION), "--limit", limit, "--modes", "harness",
            "--workers", workers, "--inner-parallel", "1", "--offline",
            "--protocol", os.environ.get("HARNESS_PROTOCOL", "full"),
            "--run-name", f"harness-{provider}"]


def main() -> None:
    from eval.end2end import eval_e2e
    eval_e2e.load_env()   # HARNESS_* settings may live in .env
    os.environ["E2E_PROVIDER"] = os.environ.get("HARNESS_PROVIDER", "local")
    (ROOT / "results" / "wearableqa").mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], *eval_args()]
    asyncio.run(eval_e2e.main())


if __name__ == "__main__":
    main()
