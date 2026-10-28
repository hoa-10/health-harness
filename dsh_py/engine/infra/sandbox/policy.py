"""File-effect confinement policy for dsh_py.

Derived from packages/sandbox/sandbox/src/index.ts and roots.ts (the
SandboxPolicy / SandboxMode vocabulary and writableRoots derivation), and
packages/shell/bash-sandbox + packages/fs/fs-sandbox (the enforcement
providers that consume that policy).

HONEST LIMITATION, read before relying on this for anything adversarial:

The original enforces confinement with REAL kernel primitives per platform
-- Landlock (a Linux LSM), Seatbelt (a macOS sandbox profile), bwrap (Linux
user namespaces) -- which intercept actual syscalls, so confinement holds
even against a malicious or buggy process. This port has none of that. It
enforces confinement at the APPLICATION layer only:

- Filesystem: genuinely solid FOR CODE THAT GOES THROUGH IT, because dsh_py's
  own fs_tool routes every read/write through SandboxedFileSystem before
  touching disk (see dsh_py/engine/infra/fs/fs_sandbox.py). It cannot stop a
  DIFFERENT code path (e.g. a bash command) from touching the filesystem
  directly.
- Shell: WEAK / best-effort only. A spawned shell command is an opaque black
  box once started -- nothing in pure Python can stop that process from
  writing anywhere the OS user account can write, exactly like running
  `rm -rf /` locally would. SandboxedShellExecutor (dsh_py/engine/infra/shell/
  shell_sandbox.py) only confines the process's *working directory* and
  rejects a small denylist of obviously dangerous command patterns BEFORE
  ever starting the process. Treat it as a guardrail against accidents, not
  a security boundary against an adversarial model or tool. Real per-OS
  kernel confinement (Landlock/Seatbelt/bwrap) is a known, tracked gap --
  see PYTHON_PORT_PLAN.md's scope notes.
"""

from __future__ import annotations
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

# Mirrors packages/sandbox/sandbox/src/index.ts's SandboxMode exactly:
# 'read-only' permits no writes at all; 'workspace-write' additionally
# permits the workspace root and the platform temp area; 'danger-full-access'
# bypasses confinement entirely (the original's explicit escape hatch, kept
# under the same name so a deployment config is not silently reinterpreted).
SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]


class SandboxViolation(PermissionError):
    """Raised when an operation would cross the sandbox policy's boundary."""


@dataclass(frozen=True)
class SandboxPolicy:
    """The file-effect policy resolved for one confined execution.

    Mirrors SandboxExecutionPolicy: a `mode` plus the `workspace_root` a
    `workspace-write` confinement is anchored to. Session-keyed per-backend
    state (the original's `sessionId`) is not modeled here -- this port has
    one policy object per executor/filesystem instance, not per call.
    """

    mode: SandboxMode
    workspace_root: Path
    # Where 'workspace-write' may write; None means the whole workspace root.
    # Set by `narrowed()` to confine one delegated node to its own directory.
    write_roots: tuple[Path, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "workspace_root", Path(self.workspace_root).resolve())
        if self.write_roots is not None:
            object.__setattr__(self, "write_roots", tuple(Path(r).resolve() for r in self.write_roots))

    def narrowed(self, write_roots: Sequence[str | Path]) -> "SandboxPolicy":
        """A child policy that may write only under `write_roots`.

        Mirrors the original's delegation rule that a child's sandbox is fixed
        by its parent and can never be widened: reads stay as the parent's,
        every new root must lie inside the parent's writable area, and a
        'read-only' parent stays read-only. 'danger-full-access' is the run's
        explicit opt-out of confinement and is passed through unchanged.

        Raises:
            SandboxViolation: if a requested root is outside the parent's writable area.
        """
        if self.mode != "workspace-write":
            return self
        parent_roots = list(self.write_roots or (self.workspace_root,))
        roots = tuple(Path(r).resolve() for r in write_roots)
        for root in roots:
            if not _is_within(root, parent_roots):
                raise SandboxViolation(f"cannot widen the sandbox: {root} is outside {parent_roots}")
        return SandboxPolicy(self.mode, self.workspace_root, roots)


# A small, clearly-labeled denylist of obviously destructive shell patterns.
# This is NOT a security boundary (see module docstring) -- it exists to
# catch accidents (a model confidently issuing a catastrophic command), not
# to resist an adversarial actor deliberately working around it.
DEFAULT_DENIED_COMMAND_PATTERNS: tuple[str, ...] = (
    r"rm\s+(-\w*r\w*f\w*|-\w*f\w*r\w*)\s+/(?:\s|$)",  # rm -rf / (and -fr, etc.)
    r"\bmkfs(\.\w+)?\b",
    r"\bdd\s+.*of=/dev/(?!null)",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",  # classic fork bomb
    r"\bshutdown\b|\breboot\b",
)


def writable_roots(policy: SandboxPolicy) -> list[Path]:
    """The canonical, deduplicated roots one confined execution may WRITE
    under. Empty under 'read-only'. Mirrors writableRoots(): the workspace
    root plus the platform temp directory (the real temp area mkstemp-family
    tools use -- omitting it would deny what 'workspace-write' promises).

    'danger-full-access' returns an empty list too, but callers must check
    `policy.mode == 'danger-full-access'` FIRST and skip the containment
    check entirely -- an empty writable-roots list must never be
    misinterpreted as "nothing is writable" for that mode.
    """
    if policy.mode != "workspace-write":
        return []
    roots = policy.write_roots if policy.write_roots is not None else (policy.workspace_root,)
    return sorted({*roots, Path(tempfile.gettempdir()).resolve()})


def _is_within(path: Path, roots: Sequence[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def check_read_allowed(policy: SandboxPolicy, path: str | Path) -> Path:
    """Validate a read target against the policy; return its resolved path.

    Simplification versus the original: the source models reads and writes
    as related but not identical vocabularies (per-backend read-root
    handling lives outside the fragment ported here). This port collapses
    reads to one rule: 'danger-full-access' allows anything; every other
    mode confines reads to the workspace root (a read-only session can still
    read its own workspace -- it just cannot write anywhere).

    Raises:
        SandboxViolation: if the resolved path is outside the workspace root
            (and mode is not 'danger-full-access').
    """
    resolved = Path(path).resolve()
    if policy.mode == "danger-full-access":
        return resolved
    if not _is_within(resolved, [policy.workspace_root]):
        raise SandboxViolation(
            f"read denied by sandbox policy ({policy.mode}): "
            f"{resolved} is outside workspace root {policy.workspace_root}"
        )
    return resolved


def check_write_allowed(policy: SandboxPolicy, path: str | Path) -> Path:
    """Validate a write target against the policy; return its resolved path.

    Raises:
        SandboxViolation: if the mode forbids writes at all ('read-only'),
            or the resolved path is outside every writable root.
    """
    resolved = Path(path).resolve()
    if policy.mode == "danger-full-access":
        return resolved
    roots = writable_roots(policy)
    if not roots or not _is_within(resolved, roots):
        raise SandboxViolation(
            f"write denied by sandbox policy ({policy.mode}): "
            f"{resolved} is outside writable roots {roots}"
        )
    # A narrowed (per-node) policy owns the workspace subtree: inside the
    # workspace only its own roots count. Otherwise the temp-dir allowance
    # would reopen the whole workspace whenever the workspace lives in temp.
    if (policy.write_roots is not None and _is_within(resolved, [policy.workspace_root])
            and not _is_within(resolved, policy.write_roots)):
        raise SandboxViolation(
            f"write denied by sandbox policy (narrowed): {resolved} is inside the workspace "
            f"but outside this node's writable roots {list(policy.write_roots)}"
        )
    return resolved


def check_command_allowed(
    command: str,
    *,
    denied_patterns: Sequence[str] = DEFAULT_DENIED_COMMAND_PATTERNS,
) -> None:
    """Reject a command line matching a known-destructive pattern.

    See the module docstring: this is a denylist guardrail against
    accidents, not an allowlist security boundary. A command that does not
    match any pattern here is NOT thereby proven safe.

    Raises:
        SandboxViolation: if `command` matches one of `denied_patterns`.
    """
    for pattern in denied_patterns:
        if re.search(pattern, command):
            raise SandboxViolation(
                f"command denied by sandbox policy (matched pattern {pattern!r}): {command!r}"
            )
