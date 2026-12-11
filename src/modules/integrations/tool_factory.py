from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import create_model

from modules.integrations.mcp_client import execute_tool


def convert_mcp_tool(
    mcp_tool: Any,
    server_url: str,
    access_token: str | None = None,
) -> StructuredTool:

    input_schema = mcp_tool.input_schema

    args_schema = create_model(
        f"{mcp_tool.name.title().replace('_', '')}Args",
        **{
            field_name: (
                Any,
                ... if field_name in input_schema.get("required", []) else None,
            )
            for field_name in input_schema.get("properties", {})
        },
    )

    async def execute_mcp_tool(**arguments):
        result = await execute_tool(
            server_url=server_url,
            tool_name=mcp_tool.name,
            arguments=arguments,
            access_token=access_token,
        )

        if result.is_error:
            raise RuntimeError(f"MCP tool execution failed: {result.content}")

        if result.structured_content is not None:
            return result.structured_content

        return "\n".join(item.text for item in result.content if hasattr(item, "text"))

    return StructuredTool.from_function(
        coroutine=execute_mcp_tool,
        name=mcp_tool.name,
        description=mcp_tool.description or mcp_tool.name,
        args_schema=args_schema,
    )
