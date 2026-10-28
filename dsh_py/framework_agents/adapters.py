"""Lazy adapters for MetaGPT DataInterpreter and InfiAgent's ReAct pipeline."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

from .runner_support import parse_agent_output


def configure_openai_environment(base_url: str, api_key: str) -> None:
    """Configure environment names used by both modern and legacy OpenAI SDKs."""
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("LLM_BASE_URL must start with http:// or https://")
    if not api_key:
        raise ValueError("LLM_API_KEY must not be empty")
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_API_BASE"] = base_url
    os.environ["OPENAI_BASE_URL"] = base_url


def _build_metagpt_config(settings: dict[str, Any]) -> Any:
    """Build MetaGPT's native config lazily so tests need not install MetaGPT."""
    from metagpt.config2 import Config
    from metagpt.configs.llm_config import LLMConfig

    return Config(llm=LLMConfig(api_type="openai", stream=False, calc_usage=False, **settings))


class UploadedFile(io.BytesIO):
    """Small Streamlit-compatible uploaded-file object expected by InfiAgent."""

    def __init__(self, path: Path, *, name: str | None = None):
        data = path.read_bytes()
        super().__init__(data)
        self.name = name or path.name
        types = {".parquet": "application/vnd.apache.parquet", ".py": "text/x-python"}
        self.type = types.get(Path(self.name).suffix.lower(), "application/octet-stream")
        self.size = len(data)

    def __len__(self) -> int:
        return self.size


def _message_text(message: Any) -> str:
    return message if isinstance(message, str) else str(getattr(message, "content", message))


async def run_metagpt(prompt: str, *, tool_file: Path,
                      valid_options: set[str],
                      role_factory: Callable[..., Any] | None = None,
                      llm_settings: dict[str, Any] | None = None,
                      config_factory: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """Run MetaGPT DataInterpreter with only the supplied Parquet tool module."""
    if role_factory is None:
        try:
            from metagpt.roles.di.data_interpreter import DataInterpreter
        except ImportError as exc:
            raise RuntimeError("MetaGPT is not installed; use a Python 3.10/3.11 env and install metagpt") from exc
        role_factory = DataInterpreter
    role_kwargs: dict[str, Any] = {
        "tools": [str(tool_file.resolve())],
        "react_mode": "react",
        "max_react_loop": 4,
        "use_reflection": False,
    }
    if llm_settings is not None:
        factory = config_factory or _build_metagpt_config
        role_kwargs["config"] = factory(llm_settings)
    role = role_factory(**role_kwargs)
    response = await role.run(prompt)
    candidates = [_message_text(response)]
    memory = getattr(role, "working_memory", None)
    if memory is not None and hasattr(memory, "get"):
        candidates.extend(_message_text(message) for message in memory.get())
    for candidate in reversed(candidates):
        try:
            parsed = parse_agent_output(candidate, valid_options)
            return {"framework": "metagpt", **parsed, "raw_response": candidate}
        except ValueError:
            continue
    raise ValueError("MetaGPT completed without a valid 'ANSWER: <label>' line")


async def run_infiagent(
    prompt: str,
    *,
    data_file: Path,
    tool_file: Path,
    model: str,
    config_path: Path,
    valid_options: set[str],
    infiagent_root: Path | None = None,
    predict_fn: Callable[..., Awaitable[str]] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the InfiAgent ReAct pipeline with Parquet and helper tools as uploaded files."""
    if base_url is not None or api_key is not None:
        if base_url is None or api_key is None:
            raise ValueError("base_url and api_key must be provided together")
        configure_openai_environment(base_url, api_key)
    if predict_fn is None:
        if infiagent_root is None:
            raise RuntimeError("--infiagent-root must point to the cloned InfiAgent/pipeline directory")
        source = infiagent_root.resolve() / "src"
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        try:
            from infiagent.services.chat_complete_service import predict
        except ImportError as exc:
            raise RuntimeError("InfiAgent pipeline dependencies are not installed; run pip install . in its pipeline directory") from exc
        predict_fn = predict
    uploads = [
        UploadedFile(data_file),
        UploadedFile(tool_file, name="wearable_parquet_tools.py"),
    ]
    response = await predict_fn(
        prompt=prompt,
        model_name=model,
        config_path=str(config_path),
        uploaded_files=uploads,
    )
    response_text = _message_text(response)
    parsed = parse_agent_output(response_text, valid_options)
    return {"framework": "infiagent", **parsed, "raw_response": response_text}
