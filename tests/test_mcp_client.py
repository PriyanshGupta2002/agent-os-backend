from contextlib import asynccontextmanager
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4
from urllib.parse import parse_qs

import pytest
import httpx2
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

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


class FakeOAuthStorage:
    def __init__(self):
        self.integration_id = uuid4()
        self.mark_reauthorization_required = AsyncMock()


def make_oauth_provider(storage=None):
    storage = storage or FakeOAuthStorage()

    async def no_redirect(url):
        return None

    async def no_callback():
        raise AssertionError("Unexpected OAuth callback")

    provider = mcp_client.DatabaseBackedOAuthClientProvider(
        server_url=mcp_client.GITHUB_MCP_SERVER_URL,
        client_metadata=OAuthClientMetadata(
            redirect_uris=["https://example.com/callback"],
            token_endpoint_auth_method="client_secret_post",
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
        ),
        storage=storage,
        redirect_handler=no_redirect,
        callback_handler=no_callback,
    )
    provider.context.client_info = OAuthClientInformationFull(
        client_id="client-id",
        client_secret="client-secret",
        token_endpoint_auth_method="client_secret_post",
    )
    provider.context.current_tokens = OAuthToken(
        access_token="old-access-token",
        refresh_token="old-refresh-token",
        token_type="Bearer",
        expires_in=0,
    )
    return provider, storage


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


@pytest.mark.asyncio
async def test_github_refresh_uses_github_oauth_endpoint_and_required_form_fields(
    caplog,
):
    provider, _ = make_oauth_provider()

    request = await provider._refresh_token()
    form = parse_qs(request.content.decode("utf-8"))

    assert str(request.url) == "https://github.com/login/oauth/access_token"
    assert form["grant_type"] == ["refresh_token"]
    assert form["refresh_token"] == ["old-refresh-token"]
    assert form["client_id"] == ["client-id"]
    assert form["client_secret"] == ["client-secret"]
    assert "client-secret" not in caplog.text
    assert "old-refresh-token" not in caplog.text


@pytest.mark.asyncio
async def test_invalid_refresh_token_marks_integration_for_reauthorization(caplog):
    provider, storage = make_oauth_provider()
    response = httpx2.Response(
        400,
        request=httpx2.Request("POST", mcp_client.GITHUB_OAUTH_TOKEN_URL),
        headers={"content-type": "application/json"},
        content=(
            b'{"error":"invalid_grant",'
            b'"error_description":"old-refresh-token is no longer valid"}'
        ),
    )

    succeeded = await provider._handle_refresh_response(response)

    assert not succeeded
    storage.mark_reauthorization_required.assert_awaited_once()
    assert "old-refresh-token" not in caplog.text
    assert any(
        record.http_status == 400
        and record.sanitized_response_body["text"].find("[REDACTED]") >= 0
        for record in caplog.records
        if hasattr(record, "sanitized_response_body")
    )


@pytest.mark.asyncio
async def test_successful_refresh_persists_rotated_refresh_token_expiry(monkeypatch):
    storage = mcp_client.DatabaseOAuthTokenStorage(uuid4(), uuid4())
    provider, _ = make_oauth_provider(storage)
    persisted = {}

    async def capture_tokens(tokens):
        persisted["tokens"] = tokens
        persisted["refresh_token_expires_in"] = (
            storage._pending_refresh_token_expires_in
        )

    monkeypatch.setattr(storage, "set_tokens", capture_tokens)
    response = httpx2.Response(
        200,
        request=httpx2.Request("POST", mcp_client.GITHUB_OAUTH_TOKEN_URL),
        headers={"content-type": "application/json"},
        content=(
            b'{"access_token":"new-access-token",'
            b'"refresh_token":"rotated-refresh-token",'
            b'"expires_in":3600,"refresh_token_expires_in":7200,'
            b'"token_type":"Bearer"}'
        ),
    )

    succeeded = await provider._handle_refresh_response(response)

    assert succeeded
    assert persisted["tokens"].access_token == "new-access-token"
    assert persisted["tokens"].refresh_token == "rotated-refresh-token"
    assert persisted["refresh_token_expires_in"] == 7200
    assert storage._pending_refresh_token_expires_in is None


@pytest.mark.asyncio
async def test_refresh_not_found_does_not_assume_refresh_token_is_invalid(caplog):
    provider, storage = make_oauth_provider()
    response = httpx2.Response(
        404,
        request=httpx2.Request("POST", mcp_client.GITHUB_OAUTH_TOKEN_URL),
        content=b"Not Found",
    )

    succeeded = await provider._handle_refresh_response(response)

    assert not succeeded
    storage.mark_reauthorization_required.assert_not_awaited()
    assert any(
        record.http_status == 404
        for record in caplog.records
        if hasattr(record, "http_status")
    )


@pytest.mark.asyncio
async def test_github_refresh_lock_serializes_sessions_for_one_integration():
    integration_id = uuid4()
    redis_lock = asyncio.Lock()
    lock_names = []

    class FakeRedis:
        def lock(self, name, *, timeout, blocking_timeout):
            lock_names.append((name, timeout, blocking_timeout))
            return redis_lock

    active_sessions = 0
    max_active_sessions = 0

    async def work():
        nonlocal active_sessions, max_active_sessions
        async with mcp_client._github_integration_lock(integration_id, FakeRedis()):
            active_sessions += 1
            max_active_sessions = max(max_active_sessions, active_sessions)
            await asyncio.sleep(0)
            active_sessions -= 1

    await asyncio.gather(work(), work())

    assert max_active_sessions == 1
    assert lock_names == [
        (f"agentos:github-oauth-refresh:{integration_id}", 180, 120),
        (f"agentos:github-oauth-refresh:{integration_id}", 180, 120),
    ]
