from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx2
import pytest

from modules.integrations import tool_factory


def create_mcp_tool():
    return SimpleNamespace(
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


@pytest.mark.asyncio
async def test_convert_mcp_tool_executes_correctly(monkeypatch):
    resolver = AsyncMock(
        return_value={
            "provider": "gmail",
            "server_url": "https://example.com/mcp",
            "access_token": "test-token",
        }
    )

    mock_execute = AsyncMock(
        return_value=SimpleNamespace(
            is_error=False,
            structured_content=None,
            content=[SimpleNamespace(text="Repositories fetched successfully")],
        )
    )

    monkeypatch.setattr(tool_factory, "execute_tool", mock_execute)

    tool = tool_factory.convert_mcp_tool(
        create_mcp_tool(),
        resolve_connection=resolver,
        provider="github",
    )

    assert tool.metadata["provider"] == "github"

    result = await tool.ainvoke({"owner": "openai"})

    assert result == "Repositories fetched successfully"

    resolver.assert_awaited_once()

    mock_execute.assert_awaited_once_with(
        server_url="https://example.com/mcp",
        tool_name="list_repositories",
        arguments={"owner": "openai"},
        access_token="test-token",
    )


@pytest.mark.asyncio
async def test_convert_mcp_tool_returns_structured_content(monkeypatch):
    resolver = AsyncMock(
        return_value={
            "provider": "gmail",
            "server_url": "https://example.com/mcp",
            "access_token": None,
        }
    )

    structured_data = {"repositories": ["repo-1", "repo-2"]}

    monkeypatch.setattr(
        tool_factory,
        "execute_tool",
        AsyncMock(
            return_value=SimpleNamespace(
                is_error=False,
                structured_content=structured_data,
                content=[],
            )
        ),
    )

    tool = tool_factory.convert_mcp_tool(
        create_mcp_tool(),
        resolve_connection=resolver,
    )

    result = await tool.ainvoke({"owner": "openai"})

    assert result == structured_data


@pytest.mark.asyncio
async def test_convert_mcp_tool_joins_multiple_text_results(monkeypatch):
    resolver = AsyncMock(
        return_value={
            "provider": "gmail",
            "server_url": "https://example.com/mcp",
            "access_token": None,
        }
    )

    monkeypatch.setattr(
        tool_factory,
        "execute_tool",
        AsyncMock(
            return_value=SimpleNamespace(
                is_error=False,
                structured_content=None,
                content=[
                    SimpleNamespace(text="First result"),
                    SimpleNamespace(text="Second result"),
                ],
            )
        ),
    )

    tool = tool_factory.convert_mcp_tool(
        create_mcp_tool(),
        resolve_connection=resolver,
    )

    result = await tool.ainvoke({"owner": "openai"})

    assert result == "First result\nSecond result"


@pytest.mark.asyncio
async def test_convert_mcp_tool_propagates_mcp_errors(monkeypatch):
    resolver = AsyncMock(
        return_value={
            "provider": "gmail",
            "server_url": "https://example.com/mcp",
            "access_token": "test-token",
        }
    )

    monkeypatch.setattr(
        tool_factory,
        "execute_tool",
        AsyncMock(
            return_value=SimpleNamespace(
                is_error=True,
                structured_content=None,
                content=[SimpleNamespace(text="Permission denied")],
            )
        ),
    )

    tool = tool_factory.convert_mcp_tool(
        create_mcp_tool(),
        resolve_connection=resolver,
    )

    with pytest.raises(RuntimeError) as error:
        await tool.ainvoke({"owner": "openai"})

    assert str(error.value) == "MCP tool 'list_repositories' failed: Permission denied"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout_error", "category"),
    [
        (httpx2.ConnectTimeout, "connect"),
        (httpx2.ReadTimeout, "read"),
        (httpx2.WriteTimeout, "write"),
        (httpx2.PoolTimeout, "pool"),
    ],
)
async def test_github_tool_timeout_is_safe_and_not_retried(
    monkeypatch,
    caplog,
    timeout_error,
    category,
):
    resolver = AsyncMock(
        return_value={
            "provider": "github",
            "id": uuid4(),
            "user_id": uuid4(),
        }
    )
    mock_execute = AsyncMock(side_effect=timeout_error("sensitive-detail"))
    monkeypatch.setattr(tool_factory, "execute_github_tool", mock_execute)

    mcp_tool = create_mcp_tool()
    mcp_tool.name = "create_repository"
    tool = tool_factory.convert_mcp_tool(
        mcp_tool,
        resolve_connection=resolver,
        provider="github",
    )

    with pytest.raises(RuntimeError) as error:
        await tool.ainvoke({"owner": "private-owner"})

    assert str(error.value) == "GitHub MCP request timed out. Please retry."
    mock_execute.assert_awaited_once()
    assert (
        "provider=github tool=create_repository timeout_category=" + category
    ) in caplog.text
    assert "private-owner" not in caplog.text
    assert "sensitive-detail" not in caplog.text


@pytest.mark.asyncio
async def test_non_github_tool_timeout_uses_safe_error_and_logs_provider(
    monkeypatch,
    caplog,
):
    resolver = AsyncMock(
        return_value={
            "provider": "gmail",
            "server_url": "https://example.com/mcp",
            "access_token": "secret-token",
        }
    )
    mock_execute = AsyncMock(side_effect=httpx2.ReadTimeout("sensitive-detail"))
    monkeypatch.setattr(tool_factory, "execute_tool", mock_execute)

    tool = tool_factory.convert_mcp_tool(
        create_mcp_tool(),
        resolve_connection=resolver,
    )

    with pytest.raises(RuntimeError) as error:
        await tool.ainvoke({"owner": "private-owner"})

    assert str(error.value) == "MCP request timed out. Please retry."
    mock_execute.assert_awaited_once()
    assert "provider=gmail tool=list_repositories timeout_category=read" in caplog.text
    assert "secret-token" not in caplog.text
    assert "private-owner" not in caplog.text


def test_convert_mcp_tool_requires_required_arguments():
    resolver = AsyncMock()

    tool = tool_factory.convert_mcp_tool(
        create_mcp_tool(),
        resolve_connection=resolver,
    )

    with pytest.raises(Exception):
        tool.args_schema.model_validate({})
