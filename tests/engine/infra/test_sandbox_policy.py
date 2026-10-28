"""Tests for the sandbox confinement policy and its FileSystem/Shell wrappers.

Derived from packages/sandbox/sandbox/src (SandboxPolicy/SandboxMode) and
the bash-sandbox/fs-sandbox enforcement providers. Verifies:
1. workspace-write allows writes/reads inside the workspace root, denies outside.
2. read-only denies ALL writes, even inside the workspace root.
3. danger-full-access bypasses confinement entirely.
4. SandboxedFileSystem actually blocks a path-traversal write before it touches disk.
5. SandboxedShellExecutor rejects a denylisted destructive command before dispatch.
6. SandboxedShellExecutor confines an unset/foreign workdir to the workspace root.
"""

from __future__ import annotations
import asyncio
import os
import tempfile
from pathlib import Path
import pytest

from dsh_py.engine.infra.fs.fs_local import LocalFileSystem
from dsh_py.engine.infra.fs.fs_sandbox import SandboxedFileSystem
from dsh_py.engine.infra.sandbox.policy import (
    SandboxPolicy,
    SandboxViolation,
    check_command_allowed,
    check_read_allowed,
    check_write_allowed,
    writable_roots,
)
from dsh_py.engine.infra.shell.base import ShellExecRequest, ShellRunResult
from dsh_py.engine.infra.shell.shell_sandbox import SandboxedShellExecutor


def _outside_everything() -> Path:
    """A path guaranteed to be outside BOTH a pytest tmp_path workspace AND
    the platform temp directory. pytest's `tmp_path` fixture itself lives
    UNDER `tempfile.gettempdir()`, and `writable_roots()` legitimately
    includes the temp directory (matching the original's writableRoots) --
    so a naive "outside" fixture built from `tmp_path`'s own siblings would
    still be inside the allowed temp root and never actually exercise the
    denial path. This is a sibling of the temp root's PARENT, which cannot
    be a descendant of the temp root itself."""
    temp_root = Path(tempfile.gettempdir()).resolve()
    return temp_root.parent / "dsh-sandbox-test-outside-of-everything"


def test_workspace_write_allows_inside_denies_outside(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = _outside_everything()

    policy = SandboxPolicy(mode="workspace-write", workspace_root=workspace)

    # Inside: fine.
    check_write_allowed(policy, workspace / "note.txt")
    check_read_allowed(policy, workspace / "note.txt")

    # Outside: denied for both.
    with pytest.raises(SandboxViolation):
        check_write_allowed(policy, outside / "escape.txt")
    with pytest.raises(SandboxViolation):
        check_read_allowed(policy, outside / "escape.txt")


def test_path_traversal_out_of_workspace_is_denied(tmp_path: Path):
    workspace = tmp_path / "workspace" / "nested"
    workspace.mkdir(parents=True)
    policy = SandboxPolicy(mode="workspace-write", workspace_root=workspace)

    # A `..`-relative path that actually walks all the way out to a
    # location outside every writable root (not just up into a sibling
    # directory that -- since pytest's tmp_path lives under the platform
    # temp dir -- would still legitimately be inside the temp writable
    # root and therefore prove nothing about traversal denial).
    outside = _outside_everything()
    traversal = Path(os.path.relpath(outside, workspace)) / "escape.txt"

    with pytest.raises(SandboxViolation):
        check_write_allowed(policy, workspace / traversal)


def test_read_only_denies_all_writes_but_allows_reads_inside(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    policy = SandboxPolicy(mode="read-only", workspace_root=workspace)

    assert writable_roots(policy) == []
    check_read_allowed(policy, workspace / "note.txt")
    with pytest.raises(SandboxViolation):
        check_write_allowed(policy, workspace / "note.txt")


def test_danger_full_access_bypasses_confinement(tmp_path: Path):
    policy = SandboxPolicy(mode="danger-full-access", workspace_root=tmp_path)
    # No exception for a path far outside the "workspace".
    check_read_allowed(policy, Path("/completely/unrelated/path"))
    check_write_allowed(policy, Path("/completely/unrelated/path"))


def test_denylisted_command_is_rejected():
    with pytest.raises(SandboxViolation):
        check_command_allowed("rm -rf /")
    with pytest.raises(SandboxViolation):
        check_command_allowed("sudo shutdown now")
    # An ordinary command is untouched.
    check_command_allowed("echo hello")


def test_sandboxed_filesystem_blocks_write_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside_target = _outside_everything() / "outside.txt"

    fs = SandboxedFileSystem(
        LocalFileSystem(),
        SandboxPolicy(mode="workspace-write", workspace_root=workspace),
    )

    with pytest.raises(SandboxViolation):
        fs.write_text(str(outside_target), "should never land on disk")

    assert not outside_target.exists()


def test_sandboxed_filesystem_allows_write_inside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "inside.txt"

    fs = SandboxedFileSystem(
        LocalFileSystem(),
        SandboxPolicy(mode="workspace-write", workspace_root=workspace),
    )
    fs.write_text(str(target), "hello")
    assert target.read_text(encoding="utf-8") == "hello"


class _RecordingExecutor:
    """A minimal ShellExecutor stub that records exactly what it was asked to run."""

    def __init__(self) -> None:
        self.last_request: ShellExecRequest | None = None

    async def run(self, request: ShellExecRequest) -> ShellRunResult:
        self.last_request = request
        return ShellRunResult(exit_code=0, stdout="ok", stderr="")


@pytest.mark.asyncio
async def test_sandboxed_shell_rejects_denylisted_command_before_dispatch(tmp_path: Path):
    inner = _RecordingExecutor()
    executor = SandboxedShellExecutor(inner, SandboxPolicy(mode="workspace-write", workspace_root=tmp_path))

    with pytest.raises(SandboxViolation):
        await executor.run(ShellExecRequest(command="rm -rf /"))

    # The inner executor must never have been reached.
    assert inner.last_request is None


@pytest.mark.asyncio
async def test_sandboxed_shell_confines_workdir_to_workspace_root(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    inner = _RecordingExecutor()
    executor = SandboxedShellExecutor(inner, SandboxPolicy(mode="workspace-write", workspace_root=workspace))

    # No workdir given -> defaults to the workspace root, not the host cwd.
    await executor.run(ShellExecRequest(command="echo hi"))
    assert inner.last_request is not None
    assert Path(inner.last_request.workdir) == workspace.resolve()


@pytest.mark.asyncio
async def test_sandboxed_shell_rejects_workdir_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    inner = _RecordingExecutor()
    executor = SandboxedShellExecutor(inner, SandboxPolicy(mode="workspace-write", workspace_root=workspace))

    with pytest.raises(SandboxViolation):
        await executor.run(ShellExecRequest(command="echo hi", workdir=str(outside)))
    assert inner.last_request is None


def test_narrowed_policy_confines_writes_to_the_node_dir_and_never_widens(tmp_path: Path):
    run = SandboxPolicy(mode="workspace-write", workspace_root=tmp_path)
    node_dir = tmp_path / "work" / "steps"
    node = run.narrowed([node_dir])
    check_write_allowed(node, node_dir / "out.csv")
    check_read_allowed(node, tmp_path / "data.csv")              # reads stay workspace-wide
    with pytest.raises(SandboxViolation):
        check_write_allowed(node, tmp_path / "data.csv")         # sibling / shared files are not writable
    with pytest.raises(SandboxViolation):
        node.narrowed([tmp_path])                                # a child of a child cannot widen
    with pytest.raises(SandboxViolation):
        run.narrowed([tmp_path.parent / "elsewhere"])
    assert SandboxPolicy("read-only", tmp_path).narrowed([node_dir]).mode == "read-only"
