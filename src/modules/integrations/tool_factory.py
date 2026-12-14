from typing import Any
from collections.abc import Awaitable, Callable

import httpx2
from langchain_core.tools import StructuredTool
from pydantic import create_model
from redis.asyncio import Redis

from modules.integrations.mcp_client import (
    execute_tool,
    execute_github_tool,
)
import logging
from modules.integrations.diagnostics import log_integration_operation

logger = logging.getLogger(__name__)


def convert_mcp_tool(
    mcp_tool: Any,
    resolve_connection: Callable[[], Awaitable[dict]],
    provider: str | None = None,
    redis: Redis | None = None,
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
        arguments = {
            key: value for key, value in arguments.items() if value is not None
        }
        integration = await resolve_connection()
        log_integration_operation(
            logger,
            operation="integration.tool.execute",
            provider=integration["provider"],
            integration_id=(
                str(integration["id"]) if integration.get("id") is not None else None
            ),
            tool_name=mcp_tool.name,
            mcp_discovery=False,
            tool_execution=True,
            outcome="started",
        )

        try:
            if integration["provider"] == "github":
                if redis is None:
                    result = await execute_github_tool(
                        user_id=integration["user_id"],
                        integration_id=integration["id"],
                        tool_name=mcp_tool.name,
                        arguments=arguments,
                    )
                else:
                    result = await execute_github_tool(
                        user_id=integration["user_id"],
                        integration_id=integration["id"],
                        tool_name=mcp_tool.name,
                        arguments=arguments,
                        redis=redis,
                    )
            else:
                result = await execute_tool(
                    server_url=integration["server_url"],
                    tool_name=mcp_tool.name,
                    arguments=arguments,
                    access_token=integration["access_token"],
                )
        except httpx2.TimeoutException as exc:
            timeout_category = next(
                (
                    category
                    for timeout_type, category in (
                        (httpx2.ConnectTimeout, "connect"),
                        (httpx2.ReadTimeout, "read"),
                        (httpx2.WriteTimeout, "write"),
                        (httpx2.PoolTimeout, "pool"),
                    )
                    if isinstance(exc, timeout_type)
                ),
                "unknown",
            )
            provider_name = integration["provider"]

            logger.warning(
                "MCP request timed out (provider=%s tool=%s timeout_category=%s)",
                provider_name,
                mcp_tool.name,
                timeout_category,
            )

            if provider_name == "github":
                message = "GitHub MCP request timed out. Please retry."
            else:
                message = "MCP request timed out. Please retry."

            raise RuntimeError(message) from None

        if result.is_error:
            error_details = "\n".join(
                item.text for item in result.content if hasattr(item, "text")
            )

            logger.error(
                "MCP tool '%s' failed: %s",
                mcp_tool.name,
                error_details,
            )

            raise RuntimeError(
                f"MCP tool '{mcp_tool.name}' failed: {error_details[:1000]}"
            )

        if result.structured_content is not None:
            return result.structured_content

        return "\n".join(item.text for item in result.content if hasattr(item, "text"))

    return StructuredTool.from_function(
        coroutine=execute_mcp_tool,
        name=mcp_tool.name,
        description=mcp_tool.description or mcp_tool.name,
        args_schema=args_schema,
        metadata={"provider": provider} if provider else None,
    )
