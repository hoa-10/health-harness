"""scripts/run_harness.py: the no-argument harness run over every WearableQA question."""

from scripts import run_harness


def test_default_run_covers_every_question_offline_and_resumes_one_file_per_provider(monkeypatch):
    monkeypatch.delenv("HARNESS_PROVIDER", raising=False)
    monkeypatch.delenv("HARNESS_WORKERS", raising=False)
    monkeypatch.delenv("HARNESS_ROUTING", raising=False)
    args = run_harness.eval_args()
    assert args[args.index("--per-category") + 1] == str(run_harness.EVERY_QUESTION)
    assert "--offline" in args and args[args.index("--modes") + 1] == "harness"
    assert args[args.index("--results") + 1].endswith("results/wearableqa/harness_wearableqa_local_lead.jsonl")
    assert "--routing" not in args
    assert args[args.index("--workers") + 1] == "1"


def test_provider_and_workers_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("HARNESS_ROUTING", raising=False)
    monkeypatch.setenv("HARNESS_PROVIDER", "itera")
    monkeypatch.setenv("HARNESS_WORKERS", "6")
    args = run_harness.eval_args()
    assert args[args.index("--results") + 1].endswith("harness_wearableqa_itera_lead.jsonl")
    assert args[args.index("--workers") + 1] == "6"


def test_old_router_setting_cannot_reenable_jev(monkeypatch):
    monkeypatch.setenv("HARNESS_ROUTING", "jev")
    args = run_harness.eval_args()
    assert args[args.index("--results") + 1].endswith("harness_wearableqa_local_lead.jsonl")
    assert "--routing" not in args


def test_a_limit_runs_only_the_first_questions_into_its_own_file(monkeypatch):
    monkeypatch.setenv("HARNESS_LIMIT", "400")
    args = run_harness.eval_args()
    assert args[args.index("--limit") + 1] == "400" and args[args.index("--results") + 1].endswith("_lead_400.jsonl")
