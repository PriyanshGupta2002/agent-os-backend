from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from modules.integrations import service


@pytest.mark.asyncio
async def test_get_user_integration_success(monkeypatch):
    user_id = uuid4()
    connection_id = uuid4()

    connection = SimpleNamespace(
        id=connection_id,
        user_id=user_id,
        provider="github",
        name="My GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        credentials_encrypted="encrypted-token",
        status="connected",
    )

    result_mock = SimpleNamespace(scalar_one_or_none=lambda: connection)

    db = SimpleNamespace(execute=AsyncMock(return_value=result_mock))

    monkeypatch.setattr(
        service,
        "decrypt_credentials",
        lambda value: "decrypted-token",
    )

    result = await service.get_user_integration(
        db,
        user_id,
        connection_id,
    )

    assert result["provider"] == "github"
    assert result["access_token"] == "decrypted-token"
    assert result["server_url"] == "https://example.com/mcp"


@pytest.mark.asyncio
async def test_integration_not_found():
    db = SimpleNamespace(
        execute=AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: None))
    )

    with pytest.raises(ValueError, match="Integration not found"):
        await service.get_user_integration(
            db,
            uuid4(),
            uuid4(),
        )


@pytest.mark.asyncio
async def test_integration_not_connected():
    connection = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="My GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        credentials_encrypted="encrypted-token",
        status="pending",
    )

    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: connection)
        )
    )

    with pytest.raises(
        ValueError,
        match="Integration is not connected",
    ):
        await service.get_user_integration(
            db,
            uuid4(),
            connection.id,
        )


@pytest.mark.asyncio
async def test_discover_user_integration_tools(monkeypatch):
    user_id = uuid4()
    connection_id = uuid4()

    integration = {
        "server_url": "https://example.com/mcp",
        "access_token": "test-token",
    }

    expected_tools = [
        SimpleNamespace(name="list_repositories"),
        SimpleNamespace(name="create_issue"),
    ]

    async def mock_get_user_integration(**kwargs):
        assert kwargs["user_id"] == user_id
        assert kwargs["connection_id"] == connection_id
        return integration

    async def mock_discover_tools(**kwargs):
        assert kwargs["server_url"] == integration["server_url"]
        assert kwargs["access_token"] == integration["access_token"]
        return expected_tools

    monkeypatch.setattr(
        service,
        "get_user_integration",
        mock_get_user_integration,
    )
    monkeypatch.setattr(
        service,
        "discover_tools",
        mock_discover_tools,
    )

    result = await service.discover_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        connection_id=connection_id,
    )

    assert result == expected_tools


@pytest.mark.asyncio
async def test_discover_tools_rejects_invalid_integration(monkeypatch):
    async def mock_get_user_integration(**kwargs):
        raise ValueError("Integration not found")

    async def mock_discover_tools(**kwargs):
        pytest.fail("MCP discovery should not be called")

    monkeypatch.setattr(
        service,
        "get_user_integration",
        mock_get_user_integration,
    )
    monkeypatch.setattr(
        service,
        "discover_tools",
        mock_discover_tools,
    )

    with pytest.raises(ValueError, match="Integration not found"):
        await service.discover_user_integration_tools(
            db=SimpleNamespace(),
            user_id=uuid4(),
            connection_id=uuid4(),
        )


@pytest.mark.asyncio
async def test_build_user_integration_tools(monkeypatch):
    integrations = [
        {
            "server_url": "https://github.com/mcp",
            "access_token": "github-token",
        },
        {
            "server_url": "https://gmail.com/mcp",
            "access_token": "gmail-token",
        },
    ]

    async def mock_get_user_integrations(**kwargs):
        return integrations

    async def mock_discover_tools(server_url, access_token):
        if "github" in server_url:
            return [
                SimpleNamespace(name="list_repositories"),
                SimpleNamespace(name="create_issue"),
            ]

        return [
            SimpleNamespace(name="search_emails"),
            SimpleNamespace(name="send_email"),
        ]

    def mock_convert_mcp_tool(
        mcp_tool,
        server_url,
        access_token,
    ):
        return SimpleNamespace(name=mcp_tool.name)

    monkeypatch.setattr(
        service,
        "get_user_integrations",
        mock_get_user_integrations,
    )
    monkeypatch.setattr(
        service,
        "discover_tools",
        mock_discover_tools,
    )
    monkeypatch.setattr(
        service,
        "convert_mcp_tool",
        mock_convert_mcp_tool,
    )

    result = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=uuid4(),
    )

    assert len(result) == 4
    assert [tool.name for tool in result] == [
        "list_repositories",
        "create_issue",
        "search_emails",
        "send_email",
    ]


@pytest.mark.asyncio
async def test_get_user_integrations(monkeypatch):
    user_id = uuid4()

    connections = [
        SimpleNamespace(
            id=uuid4(),
            provider="github",
            name="My GitHub",
            server_url="https://github.com/mcp",
            auth_type="bearer",
            credentials_encrypted="encrypted-github",
        ),
        SimpleNamespace(
            id=uuid4(),
            provider="gmail",
            name="My Gmail",
            server_url="https://gmail.com/mcp",
            auth_type="bearer",
            credentials_encrypted="encrypted-gmail",
        ),
    ]

    result_mock = SimpleNamespace(
        scalars=lambda: SimpleNamespace(all=lambda: connections)
    )

    db = SimpleNamespace(execute=AsyncMock(return_value=result_mock))

    monkeypatch.setattr(
        service,
        "decrypt_credentials",
        lambda value: f"decrypted-{value}",
    )

    result = await service.get_user_integrations(
        db=db,
        user_id=user_id,
    )

    assert len(result) == 2
    assert result[0]["provider"] == "github"
    assert result[1]["provider"] == "gmail"
    assert result[0]["access_token"] == "decrypted-encrypted-github"
    assert result[1]["access_token"] == "decrypted-encrypted-gmail"
