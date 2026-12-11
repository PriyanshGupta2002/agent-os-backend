from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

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


@pytest.mark.asyncio
async def test_mcp_sessions_use_explicit_timeouts_for_generic_and_github(
    monkeypatch,
):
    client_options = []

    class FakeHttpClient:
        def __init__(self, **kwargs):
            client_options.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    @asynccontextmanager
    async def fake_transport(url, *, http_client):
        yield object(), object()

    class FakeClientSession:
        def __init__(self, read_stream, write_stream):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def initialize(self):
            return None

    class FakeStorage:
        def __init__(self, *, user_id, integration_id):
            pass

        async def get_client_info(self):
            return object()

    monkeypatch.setattr(mcp_client.httpx2, "AsyncClient", FakeHttpClient)
    monkeypatch.setattr(mcp_client, "streamable_http_client", fake_transport)
    monkeypatch.setattr(mcp_client, "ClientSession", FakeClientSession)
    monkeypatch.setattr(mcp_client, "validate_mcp_server_url", lambda url: url)
    monkeypatch.setattr(mcp_client, "DatabaseOAuthTokenStorage", FakeStorage)
    monkeypatch.setattr(mcp_client.settings, "github_client_id", "client-id")
    monkeypatch.setattr(mcp_client.settings, "github_client_secret", "client-secret")
    monkeypatch.setattr(
        mcp_client.settings,
        "github_oauth_callback_url",
        "https://example.com/callback",
    )

    async with mcp_client.create_mcp_session("https://example.com/mcp"):
        pass

    async with mcp_client.create_github_mcp_session(
        user_id=uuid4(),
        integration_id=uuid4(),
    ):
        pass

    assert len(client_options) == 2
    for options in client_options:
        timeout = options["timeout"]
        assert timeout.connect == 10.0
        assert timeout.read == 120.0
        assert timeout.write == 30.0
        assert timeout.pool == 10.0

    assert "auth" not in client_options[0]
    assert isinstance(
        client_options[1]["auth"],
        mcp_client.DatabaseBackedOAuthClientProvider,
    )
