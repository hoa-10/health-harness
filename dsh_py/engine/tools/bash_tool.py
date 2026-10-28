"""Bash / Shell command execution tool for dsh_py.

Derived from packages/shell/tool-bash/src/index.ts.
Registered as an exclusive (barrier) capability.
"""

from __future__ import annotations
import sys
from pydantic import BaseModel, Field

from dsh_py.engine.infra.shell.base import ShellExecRequest, ShellExecutor
from dsh_py.engine.infra.shell.bash_local import LocalShellExecutor
from dsh_py.engine.tools.schema import ToolDefinition, ToolRunContext, define_tool


class BashParams(BaseModel):
    command: str = Field(description="The shell command line string to execute.")
    timeout_seconds: float = Field(default=60.0, description="Command execution timeout in seconds.")
    workdir: str | None = Field(default=None, description="Optional working directory override.")


def create_bash_tool(
    executor: ShellExecutor | None = None,
    name: str = "bash",
) -> ToolDefinition:
    """Create a ToolDefinition for running shell commands."""
    exec_impl = executor or LocalShellExecutor()

    async def execute_bash(params: BashParams, ctx: ToolRunContext) -> str:
        req = ShellExecRequest(
            command=params.command,
            workdir=params.workdir,
            timeout_seconds=params.timeout_seconds,
            signal=ctx.signal,
        )
        res = await exec_impl.run(req)

        output_parts: list[str] = []
        if res.stdout:
            output_parts.append(res.stdout)
        if res.stderr:
            output_parts.append(f"[stderr]\n{res.stderr}")

        output_str = "".join(output_parts).strip()

        if res.timed_out:
            return f"Error: Command timed out after {params.timeout_seconds}s.\n{output_str}".strip()
        if res.aborted:
            return f"Error: Command was aborted.\n{output_str}".strip()
        if res.exit_code is not None and res.exit_code != 0:
            return f"[exit code: {res.exit_code}]\n{output_str}".strip()

        return output_str if output_str else "(command exited with code 0 and empty output)"

    return define_tool(
        name=name,
        description=(
            "Execute a shell command locally in the workspace. "
            + ("The shell is cmd.exe (Windows): use cmd syntax, not bash."
               if sys.platform == "win32" else "The shell is /bin/sh.")
        ),
        parameters=BashParams,
        execute=execute_bash,
        is_concurrency_safe=False,  # Shell commands form exclusive barriers
    )
