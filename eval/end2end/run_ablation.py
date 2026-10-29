"""Run every loop protocol on one fixed question sample, then compare them.

    python eval/end2end/run_ablation.py

No arguments: edit the settings below (or set the environment variables they read). Each run gets its own
folder eval/end2end/runs/<timestamp>-<provider>/ with one results file and report per protocol, a repeat of
the reference protocol (the run-to-run noise floor) and comparison.txt. Old results are never touched.
To resume a stopped run, set ABLATION_RUN_DIR to its folder name and start the script again: finished
questions are skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]

# --- settings ------------------------------------------------------------------------------------------------
PROVIDER = os.environ.get("E2E_PROVIDER", "9router")        # "9router" (strong) or "local" (Qwen 3.5 9B)
PER_CATEGORY = int(os.environ.get("ABLATION_PER_CATEGORY", "3"))   # questions per category (16 categories)
PROTOCOLS = ("legacy", "reasoning_only", "verify_only", "full")    # the first is the reference
REPEAT_REFERENCE = True       # run the reference twice: the flips between the two are the noise floor
WORKERS = int(os.environ.get("ABLATION_WORKERS", "1" if PROVIDER == "local" else "4"))
TEMPERATURE = os.environ.get("E2E_TEMPERATURE", "0.7" if PROVIDER == "local" else "default")
MODEL = os.environ.get("ABLATION_MODEL", "" if PROVIDER == "9router"
                       else os.environ.get("LOCAL_LLM_MODEL", ""))
ROLE_MODELS = {
    "easy": os.environ.get("ABLATION_EASY_MODEL", "gh/gpt-4.1"),
    "medium": os.environ.get("ABLATION_MEDIUM_MODEL", "gh/gpt-4.1"),
    "hard": os.environ.get("ABLATION_HARD_MODEL", "gh/gpt-4.1"),
    "node": os.environ.get("ABLATION_NODE_MODEL", "gh/gpt-4o-mini"),
}


def controlled_environment(base: dict[str, str], *, provider: str, temperature: str,
                           model: str, role_models: dict[str, str] | None = None) -> dict[str, str]:
    """Child-process environment that keeps an ablation on one backend and model."""
    env = {**base, "E2E_PROVIDER": provider, "E2E_TEMPERATURE": temperature}
    if provider == "9router":
        if model:
            env.update({"NINEROUTER_ROUTE_MODE": "fixed", "NINEROUTER_MODEL": model})
        else:
            env["NINEROUTER_ROUTE_MODE"] = "pinned"
            for role, role_model in (role_models or {}).items():
                env[f"NINEROUTER_{role.upper()}_MODEL"] = role_model
    if model:
        env["E2E_REQUIRE_MODEL"] = model
    return env


def run_protocol(run_dir: str, name: str, protocol: str) -> None:
    results = f"runs/{run_dir}/{name}.jsonl"
    command = [sys.executable, "-u", str(HERE / "eval_e2e.py"), "--results", results, "--per-category",
               str(PER_CATEGORY), "--modes", "harness", "--workers", str(WORKERS), "--inner-parallel", "1",
               "--offline", "--protocol", protocol, "--run-name", f"{run_dir}/{name}"]
    env = controlled_environment(dict(os.environ), provider=PROVIDER, temperature=TEMPERATURE,
                                 model=MODEL, role_models=ROLE_MODELS)
    print(f"\n=== {name} ({protocol})", flush=True)
    done = subprocess.run(command, cwd=ROOT, env=env)
    if done.returncode != 0:
        sys.exit(f"{name} stopped (exit {done.returncode}); fix the cause and rerun with ABLATION_RUN_DIR={run_dir}")
    rows = [json.loads(line) for line in (HERE / results).read_text(encoding="utf-8").splitlines() if line.strip()]
    if rows and not any(r.get("llm_calls") for r in rows):   # a setup error, not a model result
        sys.exit(f"{name}: no question reached the model ({rows[0].get('failure')}); fix it, then delete "
                 f"{results} and rerun")


def main() -> None:
    run_dir = os.environ.get("ABLATION_RUN_DIR") or f"{time.strftime('%Y%m%d-%H%M')}-{PROVIDER}"
    model_description = MODEL or ", ".join(f"{role}={model}" for role, model in ROLE_MODELS.items())
    print(f"run folder: eval/end2end/runs/{run_dir} | provider {PROVIDER} | {PER_CATEGORY} per category | "
          f"models {model_description} | temperature {TEMPERATURE}", flush=True)
    runs = [(protocol, protocol) for protocol in PROTOCOLS]
    if REPEAT_REFERENCE:
        runs.insert(1, (f"{PROTOCOLS[0]}_repeat", PROTOCOLS[0]))
    for name, protocol in runs:
        run_protocol(run_dir, name, protocol)
    folder = HERE / "runs" / run_dir
    files = [str(folder / f"{protocol}.jsonl") for protocol in PROTOCOLS]
    command = [sys.executable, str(HERE / "compare_protocols.py"), *files]
    if REPEAT_REFERENCE:
        command += ["--noise", str(folder / f"{PROTOCOLS[0]}_repeat.jsonl")]
    subprocess.run(command, cwd=ROOT, check=True)
    (folder / f"{PROTOCOLS[0]}_comparison.txt").replace(folder / "comparison.txt")
    print(f"\ncomparison: eval/end2end/runs/{run_dir}/comparison.txt")


if __name__ == "__main__":
    main()
