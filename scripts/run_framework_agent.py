"""Run every public benchmark question with MetaGPT."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from dsh_py.framework_agents.adapters import (  # noqa: E402
    configure_openai_environment,
    run_infiagent,
    run_metagpt,
)
from dsh_py.framework_agents.runner_support import build_agent_prompt, load_questions  # noqa: E402
from dsh_py.framework_agents.wearable_parquet_tools import inspect_parquet  # noqa: E402


FRAMEWORKS = ("metagpt",)
QUESTIONS_FILE = ROOT / "data/vague_qa/all_users.jsonl"
DAILY_FILE = ROOT / "data/wearable_users/daily.parquet"
INFIAGENT_ROOT = ROOT / "external/InfiAgent/pipeline"
INFIAGENT_CONFIG = INFIAGENT_ROOT / "configs/agent_configs/react_agent_gpt4_async.yaml"
OUTPUT_FILE = ROOT / "work_runs/framework_comparison.jsonl"
RESUME = True
DRY_RUN = False


def load_env(path: Path = ROOT / ".env") -> None:
    """Load missing settings from .env while preserving process overrides."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def llm_settings() -> dict:
    return {
        "base_url": os.getenv("FRAMEWORK_LLM_BASE_URL")
        or os.getenv("LLM_BASE_URL", "http://localhost:20128/v1"),
        "api_key": os.getenv("FRAMEWORK_LLM_API_KEY")
        or os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY", ""),
        "model": os.getenv("FRAMEWORK_LLM_MODEL")
        or os.getenv("LLM_MODEL", "gh/gpt-4.1"),
        "reasoning": os.getenv("LLM_THINK") == "1",
    }


def _completed_runs() -> set[tuple[str, str]]:
    if not RESUME or not OUTPUT_FILE.is_file():
        return set()
    completed = set()
    for line in OUTPUT_FILE.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") == "success" and all(
            field in record for field in ("answer", "metric", "date_ranges")
        ):
            completed.add((str(record.get("question_id")), str(record.get("framework"))))
    return completed


def _append_record(record: dict) -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


async def run_framework(framework: str, item: dict, data_file: Path, settings: dict) -> dict:
    prompt_path = data_file.name if framework == "infiagent" else str(data_file)
    prompt = build_agent_prompt(item, prompt_path)
    if framework == "infiagent":
        prompt += (
            "\nThe uploaded wearable_parquet_tools.py contains the allowed functions. "
            "Import it in the Python tool and use only those functions to read the Parquet file.\n"
        )
    if DRY_RUN:
        return {"framework": framework, "prompt": prompt}
    valid_options = set(item["options"])
    if framework == "metagpt":
        return await run_metagpt(
            prompt,
            tool_file=ROOT / "dsh_py/framework_agents/metagpt_tools.py",
            valid_options=valid_options,
            llm_settings=settings,
        )
    if framework == "infiagent":
        return await run_infiagent(
            prompt,
            data_file=data_file,
            tool_file=ROOT / "dsh_py/framework_agents/wearable_parquet_tools.py",
            model=settings["model"],
            config_path=INFIAGENT_CONFIG.resolve(),
            valid_options=valid_options,
            infiagent_root=INFIAGENT_ROOT,
            base_url=settings["base_url"],
            api_key=settings["api_key"],
        )
    raise ValueError(f"unsupported framework: {framework}")


async def run() -> dict:
    if not QUESTIONS_FILE.is_file():
        raise ValueError(f"questions file does not exist: {QUESTIONS_FILE}")
    if not DAILY_FILE.is_file():
        raise ValueError(f"daily Parquet does not exist: {DAILY_FILE}")
    items = load_questions(QUESTIONS_FILE)
    os.environ["WEARABLE_DATA_ROOT"] = str(DAILY_FILE.parent)
    settings = llm_settings()
    if not DRY_RUN:
        configure_openai_environment(settings["base_url"], settings["api_key"])
    completed = _completed_runs()
    written = 0
    succeeded = 0

    for index, item in enumerate(items, start=1):
        inspection = inspect_parquet(str(DAILY_FILE), int(item["user_id"]))
        for framework in FRAMEWORKS:
            key = (str(item["id"]), framework)
            if key in completed:
                continue
            base = {
                "question_id": item["id"],
                "user_id": item["user_id"],
                "framework": framework,
                "data_file": str(DAILY_FILE),
            }
            if inspection["status"] != "success":
                record = {**base, "status": "error", "error": inspection["summary"]}
            else:
                try:
                    result = await run_framework(framework, item, DAILY_FILE, settings)
                    record = {**base, "status": "dry_run" if DRY_RUN else "success", **result}
                    succeeded += int(record["status"] == "success")
                except Exception as exc:
                    record = {**base, "status": "error", "error": str(exc)}
            _append_record(record)
            written += 1
            print(
                f"[{index}/{len(items)}] {item['id']} {framework}: {record['status']}",
                file=sys.stderr,
                flush=True,
            )

    return {
        "questions": len(items),
        "frameworks": list(FRAMEWORKS),
        "completed": written,
        "succeeded": succeeded,
        "skipped": len(completed),
        "output_file": str(OUTPUT_FILE),
    }


def main() -> None:
    load_env()
    try:
        summary = asyncio.run(run())
    except (RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "error", "summary": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
