from pathlib import Path
import importlib


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def test_scripts_folder_contains_only_current_vague_qa_entrypoints():
    expected = {
        "__init__.py",
        "build_user_timelines.py",
        "build_vague_qa.py",
        "review_vague_qa.py",
        "run_framework_agent.py",
        "run_sdk_agents.py",
        "run_vague_qa.py",
        "search_vague_qa.py",
        "verify_vague_qa.py",
    }
    actual = {path.name for path in SCRIPTS.iterdir() if path.is_file()}

    assert actual == expected


def test_legacy_scripts_are_preserved_outside_active_scripts_folder():
    archive = ROOT / "archive" / "legacy_scripts"
    expected = {
        "build_guidelines.py",
        "build_router_dataset.py",
        "eval_tools.py",
        "label_cohort_relative_risk.py",
        "run_wearableqa.py",
        "test_llm.py",
    }

    assert {path.name for path in archive.iterdir() if path.is_file()} == expected


def test_current_e2e_entrypoint_does_not_import_archived_scripts():
    module = importlib.import_module("eval.end2end.eval_e2e")

    assert module.DATA.name == "wearableqa_test.parquet"


def test_e2e_shell_runner_names_the_run_and_keeps_a_resume_log():
    script = (ROOT / "eval" / "end2end" / "run_e2e.sh").read_text(encoding="utf-8")

    assert "RUN_NAME=" in script and '--run-name "$RUN_NAME"' in script
    assert "PYTHONUNBUFFERED=1" in script
    assert '${RESULTS%.jsonl}.log' in script


def test_windows_runner_sets_terminal_name_log_and_four_workers():
    script = (ROOT / "eval" / "end2end" / "run_e2e.ps1").read_text(encoding="utf-8")

    assert "$Host.UI.RawUI.WindowTitle" in script
    assert 'Workers = 4' in script
    assert '--workers' in script and '--run-name' in script
    assert "Tee-Object" in script and "-Append" in script
