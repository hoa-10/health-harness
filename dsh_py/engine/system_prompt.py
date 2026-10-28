"""System prompt assembly for dsh_py.

Derived from packages/core/system-prompt/src/index.ts, cut down to what this
harness uses: named sections rendered in `order`, joined by blank lines.
(The TS version's runtime-context snapshots, {{variables}} and tool providers
were never used here; prompts fill their own placeholders before registering.)
"""

from __future__ import annotations


class SystemPromptAssembly:
    """Ordered, named system-prompt sections (ties broken by name)."""

    def __init__(self) -> None:
        self._sections: dict[str, tuple[float, str]] = {}

    def register_section(self, name: str, order: float, text: str) -> None:
        if name in self._sections:
            raise ValueError(f"Prompt section '{name}' is already registered")
        self._sections[name] = (order, text)

    def render(self) -> str:
        ordered = sorted(self._sections.items(), key=lambda kv: (kv[1][0], kv[0]))
        return "\n\n".join(text for _, (_, text) in ordered if text.strip())
