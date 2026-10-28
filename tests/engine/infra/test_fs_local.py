"""Unit tests for LocalFileSystem and filesystem tools.

Corresponds to Milestone 5 in PYTHON_PORT_PLAN.md.
"""

from __future__ import annotations
import pytest
from pathlib import Path

from dsh_py.engine.infra.fs import LocalFileSystem


def test_write_and_read_file(tmp_path: Path):
    """Verify writing text and reading with line windowing."""
    fs = LocalFileSystem(root_dir=str(tmp_path))
    file_rel = "sub/test.txt"

    fs.write_text(file_rel, "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\n")

    # Read window: offset 2, limit 2
    output = fs.read_text(file_rel, offset=2, limit=2)
    assert "Line 2" in output
    assert "Line 3" in output
    assert "Line 1" not in output
    assert "Line 4" not in output


def test_edit_file_single_and_multiple(tmp_path: Path):
    """Verify exact substring replacement and multiple occurrence guards."""
    fs = LocalFileSystem(root_dir=str(tmp_path))
    file_rel = "code.py"

    fs.write_text(file_rel, "def foo():\n    return 1\n\ndef bar():\n    return 1\n")

    # Error if target not found
    with pytest.raises(ValueError, match="not found"):
        fs.edit_text(file_rel, "def non_existent():", "def new():")

    # Error if multiple occurrences without allow_multiple
    with pytest.raises(ValueError, match="occurs 2 times"):
        fs.edit_text(file_rel, "return 1", "return 2")

    # Success with allow_multiple=True
    fs.edit_text(file_rel, "return 1", "return 2", allow_multiple=True)
    new_content = fs.read_text(file_rel)
    assert "return 2" in new_content
    assert "return 1" not in new_content


def test_stat_and_file_not_found(tmp_path: Path):
    """Verify stat information and FileNotFoundError on absent files."""
    fs = LocalFileSystem(root_dir=str(tmp_path))

    with pytest.raises(FileNotFoundError):
        fs.read_text("missing.txt")

    assert fs.stat("missing.txt") is None

    fs.write_text("exists.txt", "hello")
    st = fs.stat("exists.txt")
    assert st is not None
    assert st.is_file is True
    assert st.size == 5
