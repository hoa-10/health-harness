"""Filesystem tools (read, write, edit) for dsh_py.

Derived from packages/fs/tool-fs/src/*.
Read is parallel safe; write and edit are exclusive barriers.
"""

from __future__ import annotations
from pydantic import BaseModel, Field

from dsh_py.engine.infra.fs.base import FileSystem
from dsh_py.engine.infra.fs.fs_local import LocalFileSystem
from dsh_py.engine.tools.schema import ToolDefinition, ToolRunContext, define_tool


# --- Read Tool ---

class ReadFileParams(BaseModel):
    file_path: str = Field(description="The path of the file to read.")
    offset: int = Field(default=1, description="1-based line offset to start reading from.")
    limit: int = Field(default=2000, description="Maximum number of lines to return.")


def create_read_file_tool(
    fs: FileSystem | None = None,
    name: str = "read_file",
) -> ToolDefinition:
    """Create a ToolDefinition for reading files."""
    fs_impl = fs or LocalFileSystem()

    async def execute_read(params: ReadFileParams, ctx: ToolRunContext) -> str:
        return fs_impl.read_text(params.file_path, offset=params.offset, limit=params.limit)

    return define_tool(
        name=name,
        description="Read file contents with 1-based line windowing.",
        parameters=ReadFileParams,
        execute=execute_read,
        is_concurrency_safe=True,  # Read-only operations are parallel safe
    )


# --- Write Tool ---

class WriteFileParams(BaseModel):
    file_path: str = Field(description="The path of the file to write to.")
    content: str = Field(description="The complete text content to write.")


def create_write_file_tool(
    fs: FileSystem | None = None,
    name: str = "write_file",
) -> ToolDefinition:
    """Create a ToolDefinition for writing files."""
    fs_impl = fs or LocalFileSystem()

    async def execute_write(params: WriteFileParams, ctx: ToolRunContext) -> str:
        fs_impl.write_text(params.file_path, params.content)
        return f"Successfully wrote {len(params.content.encode('utf-8'))} bytes to {params.file_path}"

    return define_tool(
        name=name,
        description="Write text content to a file, creating parent directories if needed.",
        parameters=WriteFileParams,
        execute=execute_write,
        is_concurrency_safe=False,  # File writes form exclusive barriers
    )


# --- Edit Tool ---

class EditFileParams(BaseModel):
    file_path: str = Field(description="The path of the file to edit.")
    old_string: str = Field(description="The exact text to be replaced.")
    new_string: str = Field(description="The replacement text.")
    allow_multiple: bool = Field(default=False, description="Whether to allow replacing multiple occurrences.")


def create_edit_file_tool(
    fs: FileSystem | None = None,
    name: str = "edit_file",
) -> ToolDefinition:
    """Create a ToolDefinition for editing files."""
    fs_impl = fs or LocalFileSystem()

    async def execute_edit(params: EditFileParams, ctx: ToolRunContext) -> str:
        fs_impl.edit_text(
            params.file_path,
            params.old_string,
            params.new_string,
            allow_multiple=params.allow_multiple,
        )
        return f"Successfully edited {params.file_path}"

    return define_tool(
        name=name,
        description="Replace exact substring occurrences in a file.",
        parameters=EditFileParams,
        execute=execute_edit,
        is_concurrency_safe=False,  # File edits form exclusive barriers
    )
