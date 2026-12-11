from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from modules.integrations import mcp_client


class FakeMCPSession:

    def __init__(self):
        self.called_tool = None
        self.called_arguments = None

    async def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="list_repositories",
                    description="List GitHub repositories",
                    inputSchema={},
                ),
                SimpleNamespace(
                    name="create_issue",
                    description="Create a GitHub issue",
                    inputSchema={},
                ),
            ]
        )

    async def call_tool(self, name, arguments):
        self.called_tool = name
        self.called_arguments = arguments

        return SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="text",
                    text="Tool executed successfully",
                )
            ],
            is_error=False,
        )


@pytest.fixture
def fake_session(monkeypatch):
    session = FakeMCPSession()

    @asynccontextmanager
    async def mock_create_session(server_url, access_token=None):
        yield session

    monkeypatch.setattr(
        mcp_client,
        "create_mcp_session",
        mock_create_session,
    )

    return session


@pytest.mark.asyncio
async def test_discover_tools(fake_session):
    tools = await mcp_client.discover_tools(
        server_url="https://example.com/mcp",
        access_token="test-token",
    )

    assert len(tools) == 2
    assert tools[0].name == "list_repositories"
    assert tools[1].name == "create_issue"


@pytest.mark.asyncio
async def test_execute_tool(fake_session):
    arguments = {"owner": "openai"}

    result = await mcp_client.execute_tool(
        server_url="https://example.com/mcp",
        tool_name="list_repositories",
        arguments=arguments,
        access_token="test-token",
    )

    assert fake_session.called_tool == "list_repositories"
    assert fake_session.called_arguments == arguments
    assert result.is_error is False


@pytest.mark.asyncio
async def test_execute_tool_propagates_errors(
    fake_session,
    monkeypatch,
):
    async def failing_call_tool(name, arguments):
        raise RuntimeError("MCP server unavailable")

    monkeypatch.setattr(
        fake_session,
        "call_tool",
        failing_call_tool,
    )

    with pytest.raises(RuntimeError, match="MCP server unavailable"):
        await mcp_client.execute_tool(
            server_url="https://example.com/mcp",
            tool_name="list_repositories",
            arguments={},
        )
