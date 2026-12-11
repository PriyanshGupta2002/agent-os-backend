from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


@asynccontextmanager
async def create_mcp_session(
    server_url: str,
    access_token: str | None = None,
) -> AsyncIterator[ClientSession]:

    headers = {}

    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"

    async with httpx2.AsyncClient(headers=headers) as http_client:
        async with streamable_http_client(
            server_url,
            http_client=http_client,
        ) as (read_stream, write_stream):

            async with ClientSession(
                read_stream,
                write_stream,
            ) as session:

                await session.initialize()

                yield session


async def discover_tools(
    server_url: str,
    access_token: str | None = None,
):
    async with create_mcp_session(
        server_url,
        access_token,
    ) as session:

        result = await session.list_tools()

        return result.tools


async def execute_tool(
    server_url: str,
    tool_name: str,
    arguments: dict,
    access_token: str | None = None,
):
    async with create_mcp_session(
        server_url,
        access_token,
    ) as session:

        result = await session.call_tool(
            name=tool_name,
            arguments=arguments,
        )

        return result
