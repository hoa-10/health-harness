from __future__ import annotations

import importlib
import sys
import types


def test_metagpt_registration_shim_delegates_to_common_tools(tmp_path, monkeypatch):
    registry = types.ModuleType("metagpt.tools.tool_registry")

    def register_tool(**kwargs):
        assert kwargs["include_functions"] == ["inspect_parquet", "summarize_metric"]
        return lambda cls: cls

    registry.register_tool = register_tool
    monkeypatch.setitem(sys.modules, "metagpt", types.ModuleType("metagpt"))
    monkeypatch.setitem(sys.modules, "metagpt.tools", types.ModuleType("metagpt.tools"))
    monkeypatch.setitem(sys.modules, "metagpt.tools.tool_registry", registry)
    sys.modules.pop("dsh_py.framework_agents.metagpt_tools", None)

    data_file = tmp_path / "daily.parquet"
    data_file.write_bytes(b"PAR1")
    monkeypatch.setenv("WEARABLE_DATA_ROOT", str(tmp_path))
    common = importlib.import_module("dsh_py.framework_agents.wearable_parquet_tools")
    monkeypatch.setattr(
        common,
        "_read_user_rows",
        lambda _path, _user_id: (
            ["user_id", "date", "steps"],
            [{"user_id": 17, "date": "2024-01-01", "steps": 100.0}],
        ),
    )

    module = importlib.import_module("dsh_py.framework_agents.metagpt_tools")
    inspected = module.WearableParquetTools.inspect_parquet(str(data_file), 17)
    summarized = module.WearableParquetTools.summarize_metric(
        str(data_file), 17, "steps", "2024-01-01", "2024-01-01", "mean"
    )

    assert inspected["status"] == "success"
    assert summarized["data"]["value"] == 100.0
