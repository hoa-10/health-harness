# Framework-agent LLM configuration — TDD evidence

## User journey

As a benchmark operator, I want MetaGPT to use the shared OpenAI-compatible GPT-4.1 endpoint and produce only the required answer fields, so benchmark runs use tools correctly without wasting output tokens.

## RED evidence

Command:

```powershell
uv run python -m pytest tests/framework_agents/test_cli.py tests/framework_agents/test_runner_support.py tests/framework_agents/test_adapters.py -q
```

The new tests initially reported three intended failures: the runner still defaulted to port 8080 and `gpt-4`, the prompt lacked an output-only instruction, and MetaGPT allowed eight ReAct loops with reflection enabled. A separate test also initially failed because `.env` loading was not implemented.

## GREEN evidence

| Guarantee | Test target | Result |
|---|---|---|
| Framework-specific environment settings select `localhost:20128` and `gh/gpt-4.1` without embedding the API key in Python source | `test_cli.py` | PASS |
| `.env` values are loaded without replacing process-level overrides | `test_cli.py` | PASS |
| Prompt requires tool use and only three final lines, with no explanation | `test_runner_support.py` | PASS |
| MetaGPT is limited to four ReAct loops and reflection is disabled | `test_adapters.py` | PASS |

Focused result: `20 passed`.

Full result: `181 passed, 1 warning`. The warning is the existing Windows asyncio closed-pipe cleanup warning.

Coverage command:

```powershell
uv run --with pytest-cov python -m pytest --cov=dsh_py.framework_agents --cov-report=term-missing tests/framework_agents -q
```

Framework-agent coverage: `81%`.
