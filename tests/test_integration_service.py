from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock, Mock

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

    decrypt_credentials = Mock(return_value="decrypted-token")
    monkeypatch.setattr(service, "decrypt_credentials", decrypt_credentials)

    result = await service.get_user_integration(
        db,
        user_id,
        connection_id,
    )

    assert result["provider"] == "github"
    assert result["access_token"] is None
    assert result["server_url"] == "https://example.com/mcp"
    decrypt_credentials.assert_not_called()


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
        "provider": "gmail",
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
    user_id = uuid4()

    github_integration_id = uuid4()
    integrations = [
        {
            "id": github_integration_id,
            "provider": "github",
            "server_url": "https://github.com/mcp",
        },
        {
            "id": uuid4(),
            "provider": "gmail",
            "server_url": "https://gmail.com/mcp",
            "access_token": "gmail-token",
        },
    ]

    async def mock_get_user_integrations(**kwargs):
        assert kwargs["user_id"] == user_id
        return integrations

    async def mock_discover_github_tools(**kwargs):
        assert kwargs == {
            "user_id": user_id,
            "integration_id": github_integration_id,
        }
        return [
            SimpleNamespace(name="list_repositories"),
            SimpleNamespace(name="create_issue"),
        ]

    async def mock_discover_tools(server_url, access_token):
        assert server_url == "https://gmail.com/mcp"
        assert access_token == "gmail-token"
        return [
            SimpleNamespace(name="search_emails"),
            SimpleNamespace(name="send_email"),
        ]

    def mock_convert_mcp_tool(mcp_tool, resolve_connection, provider=None):
        assert callable(resolve_connection)
        assert provider in {"github", "gmail"}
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
        "discover_github_tools",
        mock_discover_github_tools,
    )

    monkeypatch.setattr(
        service,
        "convert_mcp_tool",
        mock_convert_mcp_tool,
    )

    result = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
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
    assert result[0]["access_token"] is None
    assert result[1]["access_token"] == "decrypted-encrypted-gmail"


@pytest.mark.asyncio
async def test_created_tool_rejects_execution_after_integration_deletion(
    monkeypatch,
):
    user_id = uuid4()
    connection_id = uuid4()

    integration = {
        "id": connection_id,
        "provider": "gmail",
        "server_url": "https://example.com/mcp",
        "access_token": "test-token",
    }

    async def mock_get_user_integrations(**kwargs):
        return [integration]

    async def mock_discover_tools(**kwargs):
        return [
            SimpleNamespace(
                name="list_repositories",
                description="List repositories",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            )
        ]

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

    mock_execute = AsyncMock()

    monkeypatch.setattr(
        "modules.integrations.tool_factory.execute_tool",
        mock_execute,
    )

    fresh_db = SimpleNamespace(
        execute=AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: None))
    )

    class FakeSessionContext:
        async def __aenter__(self):
            return fresh_db

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        service,
        "AsyncSessionLocal",
        lambda: FakeSessionContext(),
    )

    tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
    )

    with pytest.raises(ValueError, match="Integration not found"):
        await tools[0].ainvoke({})

    mock_execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_created_tool_rejects_execution_after_integration_disconnect(
    monkeypatch,
):
    user_id = uuid4()
    connection_id = uuid4()

    integration = {
        "id": connection_id,
        "provider": "gmail",
        "server_url": "https://example.com/mcp",
        "access_token": "test-token",
    }

    async def mock_get_user_integrations(**kwargs):
        return [integration]

    async def mock_discover_tools(**kwargs):
        return [
            SimpleNamespace(
                name="list_repositories",
                description="List repositories",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            )
        ]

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

    mock_execute = AsyncMock()

    monkeypatch.setattr(
        "modules.integrations.tool_factory.execute_tool",
        mock_execute,
    )

    disconnected_connection = SimpleNamespace(
        id=connection_id,
        user_id=user_id,
        status="disconnected",
        credentials_encrypted="encrypted-token",
    )

    fresh_db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(
                scalar_one_or_none=lambda: disconnected_connection
            )
        )
    )

    class FakeSessionContext:
        async def __aenter__(self):
            return fresh_db

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        service,
        "AsyncSessionLocal",
        lambda: FakeSessionContext(),
    )

    tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
    )

    with pytest.raises(ValueError, match="Integration is not connected"):
        await tools[0].ainvoke({})

    mock_execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_user_integration_success(monkeypatch):
    user_id = uuid4()

    db = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(),
        refresh=AsyncMock(),
    )

    monkeypatch.setattr(
        service,
        "validate_mcp_server_url",
        Mock(),
    )
    monkeypatch.setattr(
        service,
        "discover_tools",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        service,
        "encrypt_credentials",
        lambda value: "encrypted-token",
    )

    result = await service.create_user_integration(
        db=db,
        user_id=user_id,
        data={
            "provider": "github",
            "name": "GitHub",
            "server_url": "https://example.com/mcp",
            "auth_type": "bearer",
            "access_token": "plain-token",
        },
    )

    assert result.user_id == user_id
    assert result.provider == "github"
    assert result.status == "connected"
    assert result.credentials_encrypted == "encrypted-token"

    db.add.assert_called_once()
    db.commit.assert_awaited_once()
    db.refresh.assert_awaited_once_with(result)


@pytest.mark.asyncio
async def test_create_user_integration_rejects_bearer_without_token():
    db = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(),
    )

    with pytest.raises(ValueError, match="Access token is required"):
        await service.create_user_integration(
            db=db,
            user_id=uuid4(),
            data={
                "provider": "github",
                "name": "GitHub",
                "server_url": "https://example.com/mcp",
                "auth_type": "bearer",
                "access_token": None,
            },
        )

    db.add.assert_not_called()
    db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_user_integration_rejects_token_with_none_auth():
    db = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(),
    )

    with pytest.raises(ValueError, match="Access token is not allowed"):
        await service.create_user_integration(
            db=db,
            user_id=uuid4(),
            data={
                "provider": "github",
                "name": "GitHub",
                "server_url": "https://example.com/mcp",
                "auth_type": "none",
                "access_token": "unexpected-token",
            },
        )

    db.add.assert_not_called()
    db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_user_integration_rejects_bearer_without_token():
    db = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(),
    )

    with pytest.raises(ValueError, match="Access token is required"):
        await service.create_user_integration(
            db=db,
            user_id=uuid4(),
            data={
                "provider": "github",
                "name": "GitHub",
                "server_url": "https://example.com/mcp",
                "auth_type": "bearer",
                "access_token": None,
            },
        )

    db.add.assert_not_called()
    db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_user_integration_rejects_token_with_none_auth():
    db = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(),
    )

    with pytest.raises(ValueError, match="Access token is not allowed"):
        await service.create_user_integration(
            db=db,
            user_id=uuid4(),
            data={
                "provider": "github",
                "name": "GitHub",
                "server_url": "https://example.com/mcp",
                "auth_type": "none",
                "access_token": "unexpected-token",
            },
        )

    db.add.assert_not_called()
    db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_user_integration_does_not_save_on_discovery_failure(
    monkeypatch,
):
    db = SimpleNamespace(
        add=Mock(),
        commit=AsyncMock(),
    )

    monkeypatch.setattr(
        service,
        "validate_mcp_server_url",
        Mock(),
    )
    monkeypatch.setattr(
        service,
        "discover_tools",
        AsyncMock(side_effect=RuntimeError("MCP connection failed")),
    )

    with pytest.raises(RuntimeError, match="MCP connection failed"):
        await service.create_user_integration(
            db=db,
            user_id=uuid4(),
            data={
                "provider": "github",
                "name": "GitHub",
                "server_url": "https://example.com/mcp",
                "auth_type": "none",
                "access_token": None,
            },
        )

    db.add.assert_not_called()
    db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_user_integration_success():
    user_id = uuid4()
    connection_id = uuid4()

    connection = SimpleNamespace(
        id=connection_id,
        user_id=user_id,
    )

    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: connection)
        ),
        delete=AsyncMock(),
        commit=AsyncMock(),
    )

    result = await service.delete_user_integration(
        db=db,
        user_id=user_id,
        connection_id=connection_id,
    )

    assert result is None
    db.delete.assert_awaited_once_with(connection)
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_user_integration_rejects_other_users_connection():
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: None)
        ),
        delete=AsyncMock(),
        commit=AsyncMock(),
    )

    with pytest.raises(ValueError, match="Integration not found"):
        await service.delete_user_integration(
            db=db,
            user_id=uuid4(),
            connection_id=uuid4(),
        )

    db.delete.assert_not_awaited()
    db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_build_user_integration_tools_propagates_discovery_failure(
    monkeypatch,
):
    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(
            return_value=[
                {
                    "id": uuid4(),
                    "provider": "gmail",
                    "server_url": "https://example.com/mcp",
                    "access_token": None,
                }
            ]
        ),
    )

    monkeypatch.setattr(
        service,
        "discover_tools",
        AsyncMock(side_effect=RuntimeError("MCP unavailable")),
    )

    with pytest.raises(RuntimeError, match="MCP unavailable"):
        await service.build_user_integration_tools(
            db=SimpleNamespace(),
            user_id=uuid4(),
        )
