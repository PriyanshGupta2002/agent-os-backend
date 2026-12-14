import json
import logging
from uuid import UUID

from mcp.types import Tool
from redis.asyncio import Redis

TOOL_CACHE_TTL_SECONDS = 15 * 60
logger = logging.getLogger(__name__)


def _cache_key(user_id: UUID, integration_id: UUID, provider: str) -> str:
    return (
        f"agentos:mcp:tool-definitions:v1:{provider}:"
        f"{user_id}:{integration_id}"
    )


async def get_cached_tool_definitions(
    redis: Redis,
    *,
    user_id: UUID,
    integration_id: UUID,
    provider: str,
) -> list[Tool] | None:
    key = _cache_key(user_id, integration_id, provider)
    cached = await redis.get(key)
    if cached is None:
        return None

    try:
        definitions = json.loads(cached)
        if not isinstance(definitions, list):
            raise ValueError("Cached MCP tool definitions are not a list")
        return [Tool.model_validate(definition) for definition in definitions]
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning(
            "Invalid MCP tool definition cache; deleting entry",
            extra={
                "integration_provider": provider,
                "integration_id": str(integration_id),
                "error_type": type(exc).__name__,
            },
        )
        await redis.delete(key)
        return None


async def cache_tool_definitions(
    redis: Redis,
    *,
    user_id: UUID,
    integration_id: UUID,
    provider: str,
    tools: list[Tool],
) -> None:
    definitions = [
        {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }
        for tool in tools
    ]
    await redis.set(
        _cache_key(user_id, integration_id, provider),
        json.dumps(definitions),
        ex=TOOL_CACHE_TTL_SECONDS,
    )


async def invalidate_tool_definitions(
    redis: Redis,
    *,
    user_id: UUID,
    integration_id: UUID,
    provider: str,
) -> None:
    await redis.delete(_cache_key(user_id, integration_id, provider))
