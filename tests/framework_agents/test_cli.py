from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_framework_agent.py"
SPEC = importlib.util.spec_from_file_location("run_framework_agent", SCRIPT)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_fixed_runner_loads_all_questions_without_gold_leakage(tmp_path, monkeypatch):
    daily = tmp_path / "daily.parquet"
    daily.write_bytes(b"parquet")
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({
        "id": "u017_q01", "user_id": 17, "today": "2024-08-31",
        "question": "Tháng trước RHR?", "options": {"A": "40", "B": "42"},
        "answer": "B", "gold_query": {"metric": "rhr"},
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "QUESTIONS_FILE", questions)
    monkeypatch.setattr(runner, "DAILY_FILE", daily)
    monkeypatch.setattr(runner, "OUTPUT_FILE", tmp_path / "results.jsonl")
    monkeypatch.setattr(runner, "FRAMEWORKS", ("metagpt", "infiagent"))
    monkeypatch.setattr(runner, "DRY_RUN", True)

    async def fake_run_framework(framework, item, data_file, settings):
        prompt = runner.build_agent_prompt(item, data_file.name)
        return {"framework": framework, "answer": "A", "raw_response": prompt + "\nANSWER: A"}

    monkeypatch.setattr(runner, "run_framework", fake_run_framework)
    monkeypatch.setattr(runner, "inspect_parquet", lambda *args: {"status": "success"})
    output = asyncio.run(runner.run())

    assert output["questions"] == 1
    assert output["completed"] == 2
    records = [json.loads(line) for line in runner.OUTPUT_FILE.read_text(encoding="utf-8").splitlines()]
    assert {record["framework"] for record in records} == {"metagpt", "infiagent"}
    assert all("gold_query" not in record["raw_response"] for record in records)
    assert all('"answer": "B"' not in record["raw_response"] for record in records)


def test_default_runner_only_runs_metagpt():
    assert runner.FRAMEWORKS == ("metagpt",)


def test_resume_retries_old_success_records_without_three_output_fields(tmp_path, monkeypatch):
    output = tmp_path / "results.jsonl"
    output.write_text(
        json.dumps({"question_id": "q-old", "framework": "metagpt", "status": "success", "answer": "A"})
        + "\n"
        + json.dumps({
            "question_id": "q-new", "framework": "metagpt", "status": "success", "answer": "B",
            "metric": "steps", "date_ranges": [["2024-01-01", "2024-01-31"]],
        })
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "OUTPUT_FILE", output)
    monkeypatch.setattr(runner, "RESUME", True)

    assert runner._completed_runs() == {("q-new", "metagpt")}


def test_runner_has_no_command_line_arguments():
    source = Path(runner.__file__).read_text(encoding="utf-8")

    assert "argparse" not in source
    assert "parse_args" not in source
    assert 'add_argument("--' not in source


def test_llm_settings_use_local_openai_compatible_environment(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-1")
    monkeypatch.setenv("LLM_MODEL", "local-model")
    monkeypatch.setenv("LLM_THINK", "1")

    settings = runner.llm_settings()

    assert settings == {
        "base_url": "http://127.0.0.1:8080/v1",
        "api_key": "sk-1",
        "model": "local-model",
        "reasoning": True,
    }


def test_llm_settings_default_to_shared_endpoint_without_hardcoded_secret(monkeypatch):
    for name in (
        "FRAMEWORK_LLM_BASE_URL", "FRAMEWORK_LLM_API_KEY", "FRAMEWORK_LLM_MODEL",
        "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_THINK",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-from-environment")

    settings = runner.llm_settings()
    source = Path(runner.__file__).read_text(encoding="utf-8")

    assert settings == {
        "base_url": "http://localhost:20128/v1",
        "api_key": "test-secret-from-environment",
        "model": "gh/gpt-4.1",
        "reasoning": False,
    }
    assert "sk-31e1abeb116a479e-kpq7jq-170ec2b6" not in source


def test_load_env_supplies_key_without_overwriting_process_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_API_KEY=from-file\nLLM_MODEL=from-file-model\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "from-process")

    runner.load_env(env_file)

    assert os.environ["LLM_API_KEY"] == "from-file"
    assert os.environ["LLM_MODEL"] == "from-process"
