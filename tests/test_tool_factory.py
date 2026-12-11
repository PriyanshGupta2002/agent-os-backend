from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from modules.integrations import tool_factory


@pytest.mark.asyncio
async def test_convert_mcp_tool_executes_correctly(monkeypatch):
    mock_execute = AsyncMock(
        return_value=SimpleNamespace(
            is_error=False,
            structured_content=None,
            content=[SimpleNamespace(text="Repositories fetched successfully")],
        )
    )

    monkeypatch.setattr(
        tool_factory,
        "execute_tool",
        mock_execute,
    )

    mcp_tool = SimpleNamespace(
        name="list_repositories",
        description="List GitHub repositories",
        input_schema={
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
            },
            "required": ["owner"],
        },
    )

    tool = tool_factory.convert_mcp_tool(
        mcp_tool,
        "https://example.com/mcp",
        "test-token",
    )

    result = await tool.ainvoke({"owner": "openai"})

    assert result == "Repositories fetched successfully"

    mock_execute.assert_awaited_once_with(
        server_url="https://example.com/mcp",
        tool_name="list_repositories",
        arguments={"owner": "openai"},
        access_token="test-token",
    )


def test_convert_mcp_tool_requires_required_arguments():
    mcp_tool = SimpleNamespace(
        name="list_repositories",
        description="List GitHub repositories",
        input_schema={
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
            },
            "required": ["owner"],
        },
    )

    tool = tool_factory.convert_mcp_tool(
        mcp_tool,
        "https://example.com/mcp",
    )

    with pytest.raises(Exception):
        tool.args_schema.model_validate({})


@pytest.mark.asyncio
async def test_convert_mcp_tool_propagates_mcp_errors(monkeypatch):
    mock_execute = AsyncMock(
        return_value=SimpleNamespace(
            is_error=True,
            structured_content=None,
            content=[SimpleNamespace(text="Permission denied")],
        )
    )

    monkeypatch.setattr(
        tool_factory,
        "execute_tool",
        mock_execute,
    )

    mcp_tool = SimpleNamespace(
        name="create_issue",
        description="Create GitHub issue",
        input_schema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    )

    tool = tool_factory.convert_mcp_tool(
        mcp_tool,
        "https://example.com/mcp",
    )

    with pytest.raises(RuntimeError, match="MCP tool execution failed"):
        await tool.ainvoke({})
