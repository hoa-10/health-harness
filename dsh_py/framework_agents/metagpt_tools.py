"""MetaGPT registration shim exposing exactly two wearable Parquet tools."""

from metagpt.tools.tool_registry import register_tool

from dsh_py.framework_agents.wearable_parquet_tools import inspect_parquet as _inspect_parquet
from dsh_py.framework_agents.wearable_parquet_tools import summarize_metric as _summarize_metric


@register_tool(include_functions=["inspect_parquet", "summarize_metric"])
class WearableParquetTools:
    """Read-only inspection and aggregation for the wearable daily Parquet."""

    @staticmethod
    def inspect_parquet(file_path: str, user_id: int) -> dict:
        """Inspect columns, row count, missingness, and date coverage."""
        return _inspect_parquet(file_path, user_id)

    @staticmethod
    def summarize_metric(
        file_path: str,
        user_id: int,
        metric: str,
        start_date: str,
        end_date: str,
        operation: str = "summary",
        comparator: str = "",
        threshold: float | None = None,
        group_by: str = "none",
    ) -> dict:
        """Aggregate a metric over an inclusive date range, optionally by month."""
        return _summarize_metric(
            file_path, user_id, metric, start_date, end_date, operation, comparator, threshold, group_by
        )
