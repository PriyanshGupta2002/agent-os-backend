import asyncio
import logging
import random
from types import SimpleNamespace

import httpx2
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool

from agents.guardrails import ToolGuardrail, build_middleware
from agents.tool_retry import (
    ToolRetryMiddleware,
    classify_retryable_error,
)
from modules.integrations.errors import RetryableToolError


def make_tool(name="list_issues", provider="github", schema=None):
    async def run(**kwargs):
        return "ok"

    return StructuredTool.from_function(
        coroutine=run,
        name=name,
        description=name,
        args_schema=schema or {"type": "object", "properties": {}},
        metadata={"provider": provider, "mcp_tool_name": name},
    )


def make_request(tool, args=None):
    return SimpleNamespace(
        tool=tool,
        tool_call={"name": tool.name, "args": args or {}, "id": "call-1"},
    )


def http_error(status_code, headers=None):
    request = httpx2.Request("GET", "https://example.test")
    response = httpx2.Response(
        status_code,
        headers=headers or {},
        request=request,
    )
    return httpx2.HTTPStatusError("http error", request=request, response=response)


async def run_retry(middleware, request, handler):
    return await middleware.awrap_tool_call(request, handler)


@pytest.mark.asyncio
async def test_transient_failure_succeeds_after_retry():
    tool = make_tool()
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx2.ConnectError("temporary connection failure")
        return ToolMessage(content="ok", tool_call_id="call-1", name=tool.name)

    sleeps = []
    middleware = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep(sleeps, delay),
    )
    result = await run_retry(
        middleware,
        make_request(tool),
        handler,
    )
    assert calls["n"] == 3
    assert result.content == "ok"
    assert sleeps == [0.01, 0.02]


async def _record_sleep(sleeps, delay):
    sleeps.append(delay)


@pytest.mark.asyncio
async def test_permanent_transient_failure_stops_after_max_retries(caplog):
    tool = make_tool()
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        raise httpx2.ReadTimeout("still failing")

    sleeps = []
    middleware = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep(sleeps, delay),
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(httpx2.ReadTimeout):
            await run_retry(middleware, make_request(tool), handler)

    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert "tool.retry_exhausted" in caplog.text
    assert "total_retries=2" in caplog.text
    assert "tool=" in caplog.text
    assert "provider=" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ValueError("bad arguments"),
        PermissionError("denied"),
        http_error(400),
        http_error(401),
        http_error(403),
        http_error(404),
    ],
)
async def test_non_retryable_errors_execute_once(error):
    tool = make_tool()
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        raise error

    middleware = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep([], delay),
    )
    with pytest.raises(type(error)):
        await run_retry(middleware, make_request(tool), handler)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_write_and_denied_tools_are_not_retried():
    for name in ("create_issue", "delete_repo"):
        tool = make_tool(name=name)
        calls = {"n": 0}

        async def handler(request):
            calls["n"] += 1
            raise httpx2.ConnectError("temporary failure")

        middleware = ToolRetryMiddleware(
            max_retries=2,
            initial_delay=0.01,
            max_delay=0.05,
            jitter=False,
            sleep=lambda delay: _record_sleep([], delay),
        )
        with pytest.raises(httpx2.ConnectError):
            await run_retry(middleware, make_request(tool), handler)
        assert calls["n"] == 1


@pytest.mark.asyncio
async def test_cancellation_propagates_immediately():
    tool = make_tool()
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        raise asyncio.CancelledError()

    middleware = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep([], delay),
    )
    with pytest.raises(asyncio.CancelledError):
        await run_retry(middleware, make_request(tool), handler)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_retry_after_429_is_respected():
    tool = make_tool()
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise http_error(429, {"Retry-After": "3"})
        return ToolMessage(content="ok", tool_call_id="call-1", name=tool.name)

    sleeps = []
    middleware = ToolRetryMiddleware(
        max_retries=1,
        initial_delay=0.1,
        max_delay=8.0,
        jitter=False,
        sleep=lambda delay: _record_sleep(sleeps, delay),
    )
    await run_retry(middleware, make_request(tool), handler)
    assert calls["n"] == 2
    assert sleeps == [3.0]


@pytest.mark.asyncio
async def test_retry_after_exceeding_max_delay_stops_retry():
    tool = make_tool()
    calls = {"n": 0}

    async def handler(request):
        calls["n"] += 1
        raise http_error(429, {"Retry-After": "30"})

    middleware = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.1,
        max_delay=5.0,
        jitter=False,
        sleep=lambda delay: _record_sleep([], delay),
    )
    with pytest.raises(httpx2.HTTPStatusError):
        await run_retry(middleware, make_request(tool), handler)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_backoff_exponential_capped_and_jittered():
    middleware = ToolRetryMiddleware(
        max_retries=5,
        initial_delay=1.0,
        max_delay=8.0,
        backoff_factor=2.0,
        jitter=False,
    )
    assert middleware.compute_delay(0) == 1.0
    assert middleware.compute_delay(1) == 2.0
    assert middleware.compute_delay(2) == 4.0
    assert middleware.compute_delay(3) == 8.0
    assert middleware.compute_delay(10) == 8.0

    jittered = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=1.0,
        max_delay=8.0,
        backoff_factor=2.0,
        jitter=True,
        random_source=random.Random(7),
    )
    delay = jittered.compute_delay(0)
    assert 0.75 <= delay <= 1.25


def test_classify_retryable_errors():
    assert classify_retryable_error(httpx2.ConnectError("x")).category == "network_error"
    assert classify_retryable_error(httpx2.ReadTimeout("x")).category == "timeout"
    assert classify_retryable_error(ConnectionResetError("x")).category == "connection_error"
    assert classify_retryable_error(http_error(503)).category == "http_5xx"
    assert classify_retryable_error(http_error(429)).category == "rate_limit"
    assert classify_retryable_error(ValueError("x")) is None
    assert classify_retryable_error(http_error(401)) is None
    assert classify_retryable_error(PermissionError("x")) is None
    assert (
        classify_retryable_error(RetryableToolError("x", category="timeout")).category
        == "timeout"
    )


@pytest.mark.asyncio
async def test_guardrail_and_retry_middleware_cooperate():
    tool = make_tool("list_issues")
    calls = {"n": 0}

    async def tool_handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx2.ConnectError("temporary failure")
        return ToolMessage(
            content="result",
            tool_call_id="call-1",
            name=tool.name,
        )

    guardrail = ToolGuardrail(frozenset({tool.name}))
    retry = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep([], delay),
    )
    request = make_request(tool)

    result = await guardrail.awrap_tool_call(
        request,
        lambda req: retry.awrap_tool_call(req, tool_handler),
    )
    assert calls["n"] == 3
    assert result.status == "success"
    assert "<untrusted_data>" in result.content


@pytest.mark.asyncio
async def test_guardrail_returns_error_after_retries_exhausted():
    tool = make_tool("list_issues")
    calls = {"n": 0}

    async def tool_handler(request):
        calls["n"] += 1
        raise httpx2.ConnectError("still down")

    guardrail = ToolGuardrail(frozenset({tool.name}))
    retry = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep([], delay),
    )
    result = await guardrail.awrap_tool_call(
        make_request(tool),
        lambda req: retry.awrap_tool_call(req, tool_handler),
    )
    assert calls["n"] == 3
    assert result.status == "error"
    assert "The tool failed" in result.content


@pytest.mark.asyncio
async def test_guardrail_validation_blocks_before_retry():
    schema = {
        "type": "object",
        "properties": {"state": {"enum": ["open", "closed"]}},
        "required": ["state"],
    }
    tool = make_tool("list_issues", schema=schema)
    calls = {"n": 0}

    async def tool_handler(request):
        calls["n"] += 1
        return ToolMessage(content="ok", tool_call_id="call-1", name=tool.name)

    guardrail = ToolGuardrail(frozenset({tool.name}))
    retry = ToolRetryMiddleware(
        max_retries=2,
        initial_delay=0.01,
        max_delay=0.05,
        jitter=False,
        sleep=lambda delay: _record_sleep([], delay),
    )
    result = await guardrail.awrap_tool_call(
        make_request(tool, {"state": "invalid"}),
        lambda req: retry.awrap_tool_call(req, tool_handler),
    )
    assert calls["n"] == 0
    assert result.status == "error"


@pytest.mark.asyncio
async def test_tool_result_limit_is_configurable():
    tool = make_tool("list_issues")

    async def tool_handler(request):
        return ToolMessage(
            content="x" * 100,
            tool_call_id="call-1",
            name=tool.name,
        )

    guardrail = ToolGuardrail(frozenset({tool.name}), max_result_chars=10)
    result = await guardrail.awrap_tool_call(make_request(tool), tool_handler)
    assert "x" * 10 + "\n[truncated]" in result.content
    assert "x" * 100 not in result.content


def test_build_middleware_puts_guardrail_outside_retry():
    tool = make_tool("list_issues")
    middleware = build_middleware(
        frozenset({tool.name}),
        model_calls=5,
        tool_calls=5,
        approval_tools={"create_issue": ["approve", "reject"]},
    )
    guardrail_index = next(
        i for i, item in enumerate(middleware) if isinstance(item, ToolGuardrail)
    )
    retry_index = next(
        i for i, item in enumerate(middleware) if isinstance(item, ToolRetryMiddleware)
    )
    assert guardrail_index < retry_index
    assert type(middleware[0]).__name__ == "HumanInTheLoopMiddleware"
