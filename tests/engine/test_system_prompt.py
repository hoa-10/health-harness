import pytest

from dsh_py.engine.system_prompt import SystemPromptAssembly


def test_sections_render_in_order_and_skip_empty() -> None:
    sp = SystemPromptAssembly()
    sp.register_section("middle", order=10, text="Middle.")
    sp.register_section("first", order=-5, text="First.")
    sp.register_section("empty", order=15, text="  ")
    sp.register_section("last", order=20, text="Last {{literal}}.")
    assert sp.render() == "First.\n\nMiddle.\n\nLast {{literal}}."


def test_duplicate_section_rejected() -> None:
    sp = SystemPromptAssembly()
    sp.register_section("a", 0, "x")
    with pytest.raises(ValueError):
        sp.register_section("a", 1, "y")
