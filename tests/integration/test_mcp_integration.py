from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import socket
from types import SimpleNamespace
from uuid import uuid4

import httpx2
from mcp.server.mcpserver import MCPServer
import pytest
import pytest_asyncio
import uvicorn

from modules.integrations import mcp_client
from modules.integrations.tool_factory import convert_mcp_tool
from agents.tool_retry import ToolRetryMiddleware
from modules.integrations.errors import RetryableToolError

pytestmark = [
    pytest.mark.mcp_integration,
    pytest.mark.skipif(
        not os.getenv("RUN_MCP_INTEGRATION"),
        reason="Real MCP integration tests require RUN_MCP_INTEGRATION=1",
    ),
]


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class LocalMCPServer:
    def __init__(self):
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.calls: list[tuple[str, dict]] = []
        self.slow_calls = {"list_repositories": 0, "create_issue": 0}
        self._server = None
        self._task = None

    def _build_app(self):
        server = MCPServer("agentos-mcp-test")

        @server.tool()
        async def list_repositories(
            owner: str,
            slow_first: bool = False,
        ) -> dict:
            self.calls.append(
                (
                    "list_repositories",
                    {"owner": owner, "slow_first": slow_first},
                )
            )
            if slow_first:
                self.slow_calls["list_repositories"] += 1
                if self.slow_calls["list_repositories"] == 1:
                    await asyncio.sleep(1.0)
            return {"repositories": [f"{owner}/synthetic-repo"]}

        @server.tool()
        async def search_issues(query: str) -> dict:
            self.calls.append(("search_issues", {"query": query}))
            return {
                "issues": [
                    {"number": 11, "title": f"Synthetic match for {query}"}
                ]
            }

        @server.tool()
        async def create_issue(
            title: str,
            body: str = "",
            slow_first: bool = False,
        ) -> dict:
            self.calls.append(
                (
                    "create_issue",
                    {"title": title, "body": body, "slow_first": slow_first},
                )
            )
            if slow_first:
                self.slow_calls["create_issue"] += 1
                if self.slow_calls["create_issue"] == 1:
                    await asyncio.sleep(1.0)
            return {"number": 42, "title": title, "body": body}

        @server.tool()
        async def explode() -> str:
            self.calls.append(("explode", {}))
            raise RuntimeError("synthetic MCP failure")

        @server.tool()
        async def slow_tool(delay: float = 1.0) -> str:
            self.calls.append(("slow_tool", {"delay": delay}))
            await asyncio.sleep(delay)
            return "slow completed"

        return server.streamable_http_app(stateless_http=True)

    async def start(self):
        app = self._build_app()
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="on",
        )
        self._server = uvicorn.Server(config)
        self._task = asyncio.create_task(self._server.serve())
        for _ in range(200):
            if self._server.started:
                return
            if self._task.done():
                raise RuntimeError("Local MCP server failed to start")
            await asyncio.sleep(0.02)
        raise RuntimeError("Local MCP server startup timed out")

    async def stop(self):
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await asyncio.wait_for(self._task, timeout=5)
        self._server = None
        self._task = None


@pytest_asyncio.fixture
async def mcp_server(monkeypatch):
    server = LocalMCPServer()
    await server.start()
    original_validator = mcp_client.validate_mcp_server_url
    monkeypatch.setattr(
        mcp_client,
        "validate_mcp_server_url",
        lambda url: url,
    )

    @asynccontextmanager
    async def local_github_session(*args, **kwargs):
        async with mcp_client.create_mcp_session(server.url) as session:
            yield session

    monkeypatch.setattr(
        mcp_client,
        "create_github_mcp_session",
        local_github_session,
    )
    try:
        yield server
    finally:
        monkeypatch.setattr(
            mcp_client,
            "validate_mcp_server_url",
            original_validator,
        )
        await server.stop()


def _github_tool(server, mcp_tool_name: str):
    async def resolve_connection():
        return {
            "id": uuid4(),
            "user_id": uuid4(),
            "provider": "github",
            "name": "Local Synthetic GitHub",
            "server_url": server.url,
            "access_token": "synthetic-token",
        }

    mcp_tool = SimpleNamespace(
        name=mcp_tool_name,
        description=f"Local {mcp_tool_name}",
        input_schema={
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "title": {"type": "string"},
                "body": {"type": "string"},
                "slow_first": {"type": "boolean"},
            },
        },
    )
    return convert_mcp_tool(
        mcp_tool=mcp_tool,
        resolve_connection=resolve_connection,
        provider="github",
        integration_id=str(uuid4()),
        integration_name="Local Synthetic GitHub",
    )


@pytest.mark.asyncio
async def test_mcp_initialization_handshake_and_tool_discovery(mcp_server):
    async with mcp_client.create_mcp_session(mcp_server.url) as session:
        assert session.server_info is not None
        assert session.server_info.name == "agentos-mcp-test"
        result = await session.list_tools()
        assert {tool.name for tool in result.tools} >= {
            "list_repositories",
            "search_issues",
            "create_issue",
            "explode",
            "slow_tool",
        }

    discovered = await mcp_client.discover_tools(mcp_server.url)
    tools = {tool.name: tool for tool in discovered}
    assert "create_issue" in tools
    schema = tools["create_issue"].input_schema
    assert "title" in schema["properties"]
    assert "title" in schema["required"]
    assert mcp_server.calls == []


@pytest.mark.asyncio
async def test_mcp_tool_invocation_structured_result(mcp_server):
    result = await mcp_client.execute_tool(
        mcp_server.url,
        "list_repositories",
        {"owner": "synthetic"},
    )
    assert result.is_error is False
    assert "synthetic/synthetic-repo" in result.content[0].text
    assert mcp_server.calls == [
        ("list_repositories", {"owner": "synthetic", "slow_first": False})
    ]

    created = await mcp_client.execute_tool(
        mcp_server.url,
        "create_issue",
        {"title": "Synthetic issue", "body": "Synthetic body"},
    )
    assert created.is_error is False
    assert "Synthetic issue" in created.content[0].text


@pytest.mark.asyncio
async def test_mcp_argument_validation_does_not_execute_tool(mcp_server):
    invalid = await mcp_client.execute_tool(
        mcp_server.url,
        "create_issue",
        {"body": "missing required title"},
    )
    assert invalid.is_error is True
    assert "title" in invalid.content[0].text.lower()
    assert mcp_server.calls == []


@pytest.mark.asyncio
async def test_mcp_tool_execution_failure_is_reported(mcp_server):
    result = await mcp_client.execute_tool(mcp_server.url, "explode", {})
    assert result.is_error is True
    assert mcp_server.calls == [("explode", {})]

    tool = _github_tool(mcp_server, "explode")
    with pytest.raises(RuntimeError, match="MCP tool"):
        await tool.coroutine()


@pytest.mark.asyncio
async def test_mcp_network_timeout(mcp_server, monkeypatch):
    monkeypatch.setattr(
        mcp_client,
        "MCP_HTTP_TIMEOUT",
        httpx2.Timeout(connect=0.5, read=0.1, write=0.5, pool=0.5),
    )
    started = asyncio.get_running_loop().time()
    with pytest.raises(RetryableToolError) as exc_info:
        await mcp_client.execute_tool(
            mcp_server.url,
            "slow_tool",
            {"delay": 1.0},
        )
    elapsed = asyncio.get_running_loop().time() - started
    assert exc_info.value.category == "transport_error"
    assert elapsed < 0.8


@pytest.mark.asyncio
async def test_mcp_read_only_retry_succeeds_after_timeout(
    mcp_server,
    monkeypatch,
):
    monkeypatch.setattr(
        mcp_client,
        "MCP_HTTP_TIMEOUT",
        httpx2.Timeout(connect=0.5, read=0.1, write=0.5, pool=0.5),
    )
    tool = _github_tool(mcp_server, "list_repositories")
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    retry = ToolRetryMiddleware(
        max_retries=1,
        initial_delay=0.01,
        max_delay=0.01,
        jitter=False,
        sleep=fake_sleep,
    )

    async def handler(request):
        return await tool.coroutine(**request.tool_call["args"])

    request = SimpleNamespace(
        tool=tool,
        tool_call={
            "name": tool.name,
            "args": {"owner": "synthetic", "slow_first": True},
            "id": "call-read-retry",
        },
    )
    result = await retry.awrap_tool_call(request, handler)
    assert "synthetic/synthetic-repo" in str(result)
    assert sleeps == [0.01]
    assert len(
        [call for call in mcp_server.calls if call[0] == "list_repositories"]
    ) == 2


@pytest.mark.asyncio
async def test_mcp_write_timeout_is_not_retried(mcp_server, monkeypatch):
    monkeypatch.setattr(
        mcp_client,
        "MCP_HTTP_TIMEOUT",
        httpx2.Timeout(connect=0.5, read=0.1, write=0.5, pool=0.5),
    )
    tool = _github_tool(mcp_server, "create_issue")
    retry = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.0,
        max_delay=0.0,
        jitter=False,
    )

    async def handler(request):
        return await tool.coroutine(**request.tool_call["args"])

    request = SimpleNamespace(
        tool=tool,
        tool_call={
            "name": tool.name,
            "args": {
                "title": "Synthetic slow write",
                "slow_first": True,
            },
            "id": "call-write-no-retry",
        },
    )
    with pytest.raises(RetryableToolError, match="timed out"):
        await retry.awrap_tool_call(request, handler)
    assert len(
        [call for call in mcp_server.calls if call[0] == "create_issue"]
    ) == 1


@pytest.mark.asyncio
async def test_mcp_connection_interruption_and_reconnect(mcp_server, monkeypatch):
    before = await mcp_client.discover_tools(mcp_server.url)
    assert {tool.name for tool in before}

    await mcp_server.stop()
    with pytest.raises(RetryableToolError):
        await mcp_client.execute_tool(
            mcp_server.url,
            "list_repositories",
            {"owner": "synthetic"},
        )

    await mcp_server.start()
    after = await mcp_client.execute_tool(
        mcp_server.url,
        "list_repositories",
        {"owner": "reconnected"},
    )
    assert after.is_error is False
    assert "reconnected/synthetic-repo" in after.content[0].text
    assert ("list_repositories", {"owner": "reconnected", "slow_first": False}) in mcp_server.calls
