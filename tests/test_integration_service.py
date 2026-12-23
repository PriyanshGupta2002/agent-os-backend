import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock, Mock

from mcp.types import Tool
from mcp.shared.auth import OAuthToken
import pytest

from modules.integrations import service
from modules.integrations import tool_cache


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.expires_at = {}

    async def get(self, key):
        if self.expires_at.get(key, 0) <= monotonic():
            self.values.pop(key, None)
            self.expires_at.pop(key, None)
            return None
        return self.values.get(key)

    async def set(self, key, value, ex):
        self.values[key] = value
        self.expires_at[key] = monotonic() + ex

    async def delete(self, key):
        existed = key in self.values
        self.values.pop(key, None)
        self.expires_at.pop(key, None)
        return int(existed)

    def expire_all(self):
        for key in self.values:
            self.expires_at[key] = 0


def github_tool(name="list_repositories"):
    return Tool(
        name=name,
        description="List repositories for the authenticated user",
        inputSchema={
            "type": "object",
            "properties": {"owner": {"type": "string"}},
            "required": ["owner"],
        },
    )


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
        "id": connection_id,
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

    def mock_convert_mcp_tool(
        mcp_tool,
        resolve_connection,
        provider=None,
        integration_id=None,
        integration_name=None,
        redis=None,
    ):
        assert callable(resolve_connection)
        assert provider in {"github", "gmail"}
        assert integration_id is not None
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
async def test_first_discovery_connects_to_github_and_caches_tool_metadata(
    monkeypatch,
):
    user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()
    mcp_tool = github_tool()
    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(
            return_value=[
                {
                    "id": integration_id,
                    "provider": "github",
                    "server_url": "https://github.com/mcp",
                }
            ]
        ),
    )
    discover = AsyncMock(return_value=[mcp_tool])
    monkeypatch.setattr(service, "discover_github_tools", discover)

    tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )

    assert [tool.metadata["mcp_tool_name"] for tool in tools] == ["list_repositories"]
    assert tools[0].name.startswith("github_list_repositories_")
    assert tools[0].description == mcp_tool.description
    assert "owner" in tools[0].args_schema["properties"]
    discover.assert_awaited_once_with(
        user_id=user_id,
        integration_id=integration_id,
        redis=redis,
    )

    cache_value = next(iter(redis.values.values()))
    assert json.loads(cache_value) == [
        {
            "name": mcp_tool.name,
            "description": mcp_tool.description,
            "inputSchema": mcp_tool.input_schema,
        }
    ]
    assert "access_token" not in cache_value
    assert tool_cache.TOOL_CACHE_TTL_SECONDS == 15 * 60


@pytest.mark.asyncio
async def test_second_agent_construction_uses_cached_github_definitions(
    monkeypatch,
):
    user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()
    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(
            return_value=[
                {
                    "id": integration_id,
                    "provider": "github",
                    "server_url": "https://github.com/mcp",
                }
            ]
        ),
    )
    discover = AsyncMock(return_value=[github_tool()])
    monkeypatch.setattr(service, "discover_github_tools", discover)

    first_tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )
    second_tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )

    assert [tool.metadata["mcp_tool_name"] for tool in first_tools] == [
        "list_repositories"
    ]
    assert [tool.metadata["mcp_tool_name"] for tool in second_tools] == [
        "list_repositories"
    ]
    assert first_tools[0].name == second_tools[0].name
    discover.assert_awaited_once()


@pytest.mark.asyncio
async def test_github_tool_cache_is_scoped_to_user_id(
    monkeypatch,
):
    user_id = uuid4()
    other_user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()

    async def get_integrations(**kwargs):
        return [
            {
                "id": integration_id,
                "user_id": kwargs["user_id"],
                "provider": "github",
                "server_url": "https://github.com/mcp",
            }
        ]

    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(side_effect=get_integrations),
    )
    discover = AsyncMock(return_value=[github_tool()])
    monkeypatch.setattr(service, "discover_github_tools", discover)

    first_tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )
    other_user_tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=other_user_id,
        redis=redis,
    )

    assert [tool.metadata["mcp_tool_name"] for tool in first_tools] == [
        "list_repositories"
    ]
    assert [tool.metadata["mcp_tool_name"] for tool in other_user_tools] == [
        "list_repositories"
    ]
    assert discover.await_count == 2
    assert len(redis.values) == 2
    assert len(set(redis.values)) == 2


@pytest.mark.asyncio
async def test_expired_github_tool_cache_triggers_fresh_discovery(monkeypatch):
    user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()
    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(
            return_value=[
                {
                    "id": integration_id,
                    "provider": "github",
                    "server_url": "https://github.com/mcp",
                }
            ]
        ),
    )
    discover = AsyncMock(return_value=[github_tool()])
    monkeypatch.setattr(service, "discover_github_tools", discover)

    await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )
    redis.expire_all()
    await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )
    assert discover.await_count == 2


@pytest.mark.asyncio
async def test_failed_github_discovery_does_not_break_other_integrations(
    monkeypatch,
    caplog,
):
    user_id = uuid4()
    github_id = uuid4()
    gmail_id = uuid4()
    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(
            return_value=[
                {
                    "id": github_id,
                    "provider": "github",
                    "server_url": "https://github.com/mcp",
                },
                {
                    "id": gmail_id,
                    "provider": "gmail",
                    "server_url": "https://gmail.com/mcp",
                    "access_token": "fresh-gmail-token",
                },
            ]
        ),
    )
    monkeypatch.setattr(
        service,
        "discover_github_tools",
        AsyncMock(side_effect=RuntimeError("OAuth refresh failed")),
    )
    gmail_tool = SimpleNamespace(
        name="search_emails",
        description="Search email",
        input_schema={"type": "object", "properties": {}, "required": []},
    )
    discover_other = AsyncMock(return_value=[gmail_tool])
    monkeypatch.setattr(
        service,
        "discover_tools",
        discover_other,
    )

    tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=FakeRedis(),
    )

    assert [tool.metadata["mcp_tool_name"] for tool in tools] == ["search_emails"]
    assert discover_other.awaited_once
    failure_logs = [
        record
        for record in caplog.records
        if getattr(record, "outcome", None) == "failed"
        and getattr(record, "operation", None) == "integration.tools.discover"
    ]
    assert len(failure_logs) == 1
    assert failure_logs[0].integration_provider == "github"
    assert failure_logs[0].integration_id == str(github_id)


@pytest.mark.asyncio
async def test_cached_tool_execution_uses_fresh_credentials_and_checks_status(
    monkeypatch,
):
    user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()
    monkeypatch.setattr(
        service,
        "get_user_integrations",
        AsyncMock(
            return_value=[
                {
                    "id": integration_id,
                    "provider": "gmail",
                    "server_url": "https://gmail.com/mcp",
                    "access_token": "old-token",
                }
            ]
        ),
    )
    discover = AsyncMock(return_value=[github_tool()])
    monkeypatch.setattr(service, "discover_tools", discover)

    current_connection = {
        "id": integration_id,
        "user_id": user_id,
        "provider": "gmail",
        "status": "connected",
        "server_url": "https://gmail.com/mcp",
        "access_token": "fresh-token",
    }
    get_connection = AsyncMock(return_value=current_connection)
    monkeypatch.setattr(service, "get_user_integration", get_connection)

    class FakeSessionContext:
        async def __aenter__(self):
            return SimpleNamespace()

        async def __aexit__(self, *_):
            return None

    monkeypatch.setattr(service, "AsyncSessionLocal", FakeSessionContext)
    execute = AsyncMock(
        return_value=SimpleNamespace(
            is_error=False,
            structured_content={"ok": True},
            content=[],
        )
    )
    monkeypatch.setattr("modules.integrations.tool_factory.execute_tool", execute)

    await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )
    cached_tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        redis=redis,
    )

    result = await cached_tools[0].ainvoke({"owner": "example"})
    assert result == {"ok": True}
    discover.assert_awaited_once()
    execute.assert_awaited_once_with(
        server_url="https://gmail.com/mcp",
        tool_name="list_repositories",
        arguments={"owner": "example"},
        access_token="fresh-token",
    )

    get_connection.side_effect = ValueError("Integration is not connected")
    with pytest.raises(ValueError, match="Integration is not connected"):
        await cached_tools[0].ainvoke({"owner": "example"})
    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_manual_tool_refresh_replaces_cached_definitions(monkeypatch):
    user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()
    await tool_cache.cache_tool_definitions(
        redis,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
        tools=[github_tool("old_tool")],
    )
    monkeypatch.setattr(
        service,
        "get_user_integration",
        AsyncMock(
            return_value={
                "id": integration_id,
                "user_id": user_id,
                "provider": "github",
                "status": "connected",
                "server_url": "https://github.com/mcp",
            }
        ),
    )
    discover = AsyncMock(return_value=[github_tool("new_tool")])
    monkeypatch.setattr(service, "discover_github_tools", discover)

    tools = await service.discover_user_integration_tools(
        db=SimpleNamespace(),
        user_id=user_id,
        connection_id=integration_id,
        redis=redis,
    )
    cached = await tool_cache.get_cached_tool_definitions(
        redis,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )

    assert [tool.name for tool in tools] == ["new_tool"]
    assert [tool.name for tool in cached] == ["new_tool"]
    discover.assert_awaited_once()


@pytest.mark.asyncio
async def test_deleting_integration_invalidates_tool_cache():
    user_id = uuid4()
    integration_id = uuid4()
    redis = FakeRedis()
    connection = SimpleNamespace(provider="github")
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(
                scalar_one_or_none=lambda: connection,
            )
        ),
        delete=AsyncMock(),
        commit=AsyncMock(),
    )
    await tool_cache.cache_tool_definitions(
        redis,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
        tools=[github_tool()],
    )

    await service.delete_user_integration(
        db=db,
        user_id=user_id,
        connection_id=integration_id,
        redis=redis,
    )

    assert redis.values == {}
    db.delete.assert_awaited_once_with(connection)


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
            "provider": "custom",
            "name": "GitHub",
            "server_url": "https://example.com/mcp",
            "auth_type": "bearer",
            "access_token": "plain-token",
        },
    )

    assert result.user_id == user_id
    assert result.provider == "custom"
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
                "provider": "custom",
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
                "provider": "custom",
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
                "provider": "custom",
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
                "provider": "custom",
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
                "provider": "custom",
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
async def test_prepare_github_reconnect_clears_credentials_and_invalidates_cache():
    user_id = uuid4()
    integration_id = uuid4()
    connection = SimpleNamespace(
        id=integration_id,
        user_id=user_id,
        provider="github",
        status="connected",
        credentials_encrypted="encrypted-access",
        refresh_token_encrypted="encrypted-refresh",
        access_token_expires_at=datetime.now(timezone.utc),
        refresh_token_expires_at=datetime.now(timezone.utc),
        scopes="read:user",
    )
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: connection)
        ),
        commit=AsyncMock(),
        refresh=AsyncMock(),
    )
    redis = FakeRedis()
    await tool_cache.cache_tool_definitions(
        redis,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
        tools=[github_tool()],
    )

    result = await service.prepare_github_reconnect(
        db=db,
        user_id=user_id,
        integration_id=integration_id,
        redis=redis,
    )

    assert result is connection
    assert connection.status == "reauthorization_required"
    assert connection.credentials_encrypted is None
    assert connection.refresh_token_encrypted is None
    assert connection.access_token_expires_at is None
    assert connection.refresh_token_expires_at is None
    assert connection.scopes is None
    assert redis.values == {}
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_build_user_integration_tools_isolates_discovery_failure(monkeypatch):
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

    tools = await service.build_user_integration_tools(
        db=SimpleNamespace(),
        user_id=uuid4(),
    )

    assert tools == []


class OAuthCompletionDB:
    def __init__(self, results):
        self.results = list(results)
        self.statements = []
        self.commit = AsyncMock()
        self.rollback = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def execute(self, statement):
        self.statements.append(statement)
        if self.results:
            return self.results.pop(0)
        return SimpleNamespace(scalar_one_or_none=lambda: None)



def scalar_result(value):
    return SimpleNamespace(scalar_one_or_none=lambda: value)


def compiled_params(statement):
    return statement.compile().params


@pytest.mark.asyncio
async def test_github_oauth_completion_verifies_and_persists_identity(monkeypatch):
    user_id = uuid4()
    integration_id = uuid4()
    attempt_id = uuid4()
    connection = SimpleNamespace(provider_account_id="42")
    attempt = SimpleNamespace(
        consumed_at=None,
        callback_error=None,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )
    claim_db = OAuthCompletionDB(
        [
            scalar_result(connection),
            scalar_result(attempt_id),
            scalar_result(attempt),
        ]
    )
    finish_db = OAuthCompletionDB(
        [scalar_result(integration_id), scalar_result(None)]
    )
    sessions = iter([claim_db, finish_db])
    monkeypatch.setattr(service, "AsyncSessionLocal", lambda: next(sessions))

    class FakeStorage:
        def __init__(self, **kwargs):
            pass

        async def get_tokens(self):
            return OAuthToken(
                access_token="fresh-access-token",
                refresh_token="fresh-refresh-token",
                token_type="Bearer",
            )

    monkeypatch.setattr(service, "DatabaseOAuthTokenStorage", FakeStorage)
    monkeypatch.setattr(
        service,
        "get_github_user",
        AsyncMock(
            return_value={
                "github_id": 42,
                "github_login": "octocat",
                "avatar_url": "https://example.com/avatar.png",
            }
        ),
    )

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[github_tool()])

    @asynccontextmanager
    async def fake_mcp_session(**kwargs):
        yield FakeSession()

    monkeypatch.setattr(service, "create_github_mcp_session", fake_mcp_session)

    await service.complete_github_mcp_oauth(
        user_id=user_id,
        integration_id=integration_id,
        attempt_id=attempt_id,
    )

    connection_update = finish_db.statements[0]
    params = compiled_params(connection_update)
    assert params["status"] == "connected"
    assert params["provider_account_id"] == "42"
    assert params["provider_account_login"] == "octocat"
    assert params["provider_avatar_url"] == "https://example.com/avatar.png"
    assert claim_db.commit.await_count == 1
    assert finish_db.commit.await_count == 1


@pytest.mark.asyncio
async def test_github_oauth_transient_error_after_callback_consumption_is_retryable(
    monkeypatch,
):
    from datetime import datetime, timezone

    user_id = uuid4()
    integration_id = uuid4()
    attempt_id = uuid4()
    connection = SimpleNamespace(provider_account_id="42")
    attempt = SimpleNamespace(
        consumed_at=datetime.now(timezone.utc),
        callback_error=None,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )
    claim_db = OAuthCompletionDB(
        [
            scalar_result(connection),
            scalar_result(attempt_id),
            scalar_result(attempt),
        ]
    )
    release_db = OAuthCompletionDB([])
    sessions = iter([claim_db, release_db])
    monkeypatch.setattr(service, "AsyncSessionLocal", lambda: next(sessions))

    class FakeStorage:
        def __init__(self, **kwargs):
            pass

        async def get_tokens(self):
            return OAuthToken(
                access_token="fresh-access-token",
                refresh_token="fresh-refresh-token",
                token_type="Bearer",
            )

    monkeypatch.setattr(service, "DatabaseOAuthTokenStorage", FakeStorage)
    monkeypatch.setattr(
        service,
        "get_github_user",
        AsyncMock(side_effect=RuntimeError("transient network error")),
    )

    with pytest.raises(RuntimeError, match="transient network error"):
        await service.complete_github_mcp_oauth(
            user_id=user_id,
            integration_id=integration_id,
            attempt_id=attempt_id,
        )


@pytest.mark.asyncio
async def test_github_oauth_transient_error_before_callback_consumption_is_retryable(
    monkeypatch,
):
    user_id = uuid4()
    integration_id = uuid4()
    attempt_id = uuid4()
    connection = SimpleNamespace(provider_account_id="42")
    attempt = SimpleNamespace(
        consumed_at=None,
        callback_error=None,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )
    claim_db = OAuthCompletionDB(
        [
            scalar_result(connection),
            scalar_result(attempt_id),
            scalar_result(attempt),
        ]
    )
    release_db = OAuthCompletionDB([])
    sessions = iter([claim_db, release_db])
    monkeypatch.setattr(service, "AsyncSessionLocal", lambda: next(sessions))

    class FakeStorage:
        def __init__(self, **kwargs):
            pass

        async def get_tokens(self):
            return OAuthToken(
                access_token="fresh-access-token",
                refresh_token="fresh-refresh-token",
                token_type="Bearer",
            )

    monkeypatch.setattr(service, "DatabaseOAuthTokenStorage", FakeStorage)

    @asynccontextmanager
    async def failing_mcp_session(**kwargs):
        raise RuntimeError("transient handshake failure")
        yield

    monkeypatch.setattr(service, "create_github_mcp_session", failing_mcp_session)

    with pytest.raises(RuntimeError, match="transient handshake failure"):
        await service.complete_github_mcp_oauth(
            user_id=user_id,
            integration_id=integration_id,
            attempt_id=attempt_id,
        )


@pytest.mark.asyncio
async def test_github_reconnect_rejects_a_different_authenticated_account(
    monkeypatch,
):
    user_id = uuid4()
    integration_id = uuid4()
    attempt_id = uuid4()
    connection = SimpleNamespace(provider_account_id="42")
    attempt = SimpleNamespace(
        consumed_at=None,
        callback_error=None,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )
    claim_db = OAuthCompletionDB(
        [
            scalar_result(connection),
            scalar_result(attempt_id),
            scalar_result(attempt),
        ]
    )
    failure_db = OAuthCompletionDB([])
    sessions = iter([claim_db, failure_db])
    monkeypatch.setattr(service, "AsyncSessionLocal", lambda: next(sessions))

    class FakeStorage:
        def __init__(self, **kwargs):
            pass

        async def get_tokens(self):
            return OAuthToken(access_token="fresh-access-token", token_type="Bearer")

    monkeypatch.setattr(service, "DatabaseOAuthTokenStorage", FakeStorage)
    monkeypatch.setattr(
        service,
        "get_github_user",
        AsyncMock(
            return_value={
                "github_id": 99,
                "github_login": "different-user",
                "avatar_url": None,
            }
        ),
    )

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[github_tool()])

    @asynccontextmanager
    async def fake_mcp_session(**kwargs):
        yield FakeSession()

    monkeypatch.setattr(service, "create_github_mcp_session", fake_mcp_session)

    with pytest.raises(RuntimeError, match="verification failed"):
        await service.complete_github_mcp_oauth(
            user_id=user_id,
            integration_id=integration_id,
            attempt_id=attempt_id,
        )

    integration_failure_params = compiled_params(failure_db.statements[0])
    attempt_failure_params = compiled_params(failure_db.statements[1])
    assert integration_failure_params["status"] == "reauthorization_required"
    assert attempt_failure_params["callback_error"] == "github_account_mismatch"
    assert failure_db.commit.await_count == 1
