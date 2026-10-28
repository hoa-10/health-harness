# Tool contract and registry TDD evidence

## Architecture

The public tool-calling layer now has three data contracts:

- `ToolDefinition`: model-facing schema plus execution policy.
- `ToolCall`: call id, exact registered name, arguments, agent and cancellation signal.
- `ToolResult`: typed success or failure observation.

The interface layer contains:

- `BaseTool.name()`: stable identity.
- `BaseTool.definition()`: schema and policy contract.
- `BaseTool.execute()`: implementation invoked only through the registry.
- `ToolRegistry.register()`: accepts a `BaseTool` or the existing functional
  `ToolDefinition` adapter.
- `ToolRegistry.get_available_tools(allowed_names)`: deterministic model-facing
  action space, restricted by a subagent allowlist when supplied.
- `ToolRegistry.execute()`: exact-name resolution and the guarded execution pipeline.

The registry deliberately does not fuzzy-match or semantically guess tool names;
tool selection remains observable agent behavior in benchmarks.

## Compatibility

Existing tools created by `define_tool()` continue to work. `schemas()` remains an alias
of `get_available_tools()`, and the longer `ToolExecutionInput` / `ToolExecutionResult`
names remain available alongside `ToolCall` / `ToolResult`.

## TDD cases

- A class-based `BaseTool` can be registered, discovered through an allowlist, routed,
  validated, executed and disposed.
- A mismatch between `name()` and `definition().name` fails registration.
- Functional tools and the existing execution pipeline retain their prior behavior.
