# Benchmark scripts cleanup — TDD evidence

## User journey

The active `scripts/` directory contains only the current Vague-QA benchmark pipeline. Older benchmark utilities remain recoverable under `archive/legacy_scripts/`.

## Red phase

`tests/test_scripts_layout.py` initially failed because six legacy files were still active and the archive directory did not exist. After moving them, the focused suite exposed a hidden dependency: `run_vague_qa.py` imported `load_env` from the archived `run_wearableqa.py`.

## Green phase

- Moved six legacy scripts to `archive/legacy_scripts/`.
- Made `scripts/run_vague_qa.py` self-contained by defining `load_env` locally.
- Removed generated `scripts/__pycache__/`; Python recreates it when needed.
- Focused verification: `39 passed`.
- Full verification: `178 passed, 1 warning`.
- Framework-agent coverage: `81%`.

Commands:

```powershell
uv run python -m pytest tests/wearable/test_vague_qa.py tests/test_scripts_layout.py tests/framework_agents -q
uv run python -m pytest -q
uv run --with pytest-cov python -m pytest --cov=dsh_py.framework_agents --cov-report=term-missing tests/framework_agents tests/test_scripts_layout.py tests/wearable/test_vague_qa.py -q
```

The remaining warning is an existing Windows asyncio closed-pipe cleanup warning in `tests/engine/tools/test_pipeline.py`; it does not fail the suite.
