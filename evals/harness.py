"""Harness that runs the real AgentOS graph with scripted external boundaries.

The LangGraph graph, middleware, tool conversion, tool guardrails, model
routing/fallback, memory, privacy and protocol execution are production code.
Only the LLM provider and external MCP calls are replaced with synthetic
scripted models/tools so deterministic checks stay offline and reproducible.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
import inspect
import json
import os
from types import SimpleNamespace
from typing import Any, Callable
from uuid import UUID, uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from pydantic import PrivateAttr
from unittest.mock import patch

import agents.model_router as model_router
import agents.supervisor as supervisor
from modules.agent_protocol.services import AgentProtocolService
from modules.chat.services import stream_chat
from modules.integrations import tool_factory
from modules.integrations.tool_factory import convert_mcp_tool
from modules.runs.manager import RunManager

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

SYNTHETIC_USAGE = {
    "input_tokens": 12,
    "output_tokens": 6,
    "total_tokens": 18,
}

TOOL_SCHEMAS: dict[tuple[str, str], dict[str, Any]] = {
    ("github", "list_issues"): {
        "type": "object",
        "properties": {
            "repo": {"type": "string", "description": "Synthetic repository name"},
        },
        "required": ["repo"],
    },
    ("github", "search_issues"): {
        "type": "object",
        "properties": {
            "repo": {"type": "string"},
            "query": {"type": "string"},
        },
        "required": ["repo", "query"],
    },
    ("github", "create_issue"): {
        "type": "object",
        "properties": {
            "repo": {"type": "string"},
            "title": {"type": "string"},
            "body": {"type": "string"},
        },
        "required": ["repo", "title"],
    },
    ("tavily", "tavily_search"): {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}

DEFAULT_TOOL_RESULTS: dict[str, Any] = {
    "list_issues": {
        "issues": [
            {"number": 11, "title": "Flaky test in synthetic job"},
            {"number": 12, "title": "Document synthetic setup"},
        ]
    },
    "search_issues": {
        "items": [{"number": 11, "title": "Flaky test in synthetic job"}]
    },
    "create_issue": {
        "number": 99,
        "html_url": "https://example.test/synthetic-demo/issues/99",
    },
    "tavily_search": {
        "results": [
            {
                "title": "Synthetic Python release note",
                "url": "https://example.test/python-release",
            }
        ]
    },
}


def ai_message(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage_metadata: dict[str, Any] | None = None,
    response_metadata: dict[str, Any] | None = None,
) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata=usage_metadata
        if usage_metadata is not None
        else dict(SYNTHETIC_USAGE),
        response_metadata=response_metadata or {},
    )


class ScriptedChatModel(BaseChatModel):
    """Deterministic chat model used only at the provider boundary."""

    model_name: str = "scripted"
    script: Any = None
    provider_name: str = "openrouter"
    profile: Any = {"max_input_tokens": 128_000}

    _call_count: int = PrivateAttr(default=0)
    _requests: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def requests(self) -> list[list[BaseMessage]]:
        return self._requests

    def _next_message(self, messages: list[BaseMessage]) -> AIMessage:
        index = self._call_count
        self._call_count += 1
        self._requests.append([message.model_copy(deep=True) for message in messages])
        response = self.script(self.model_name, index, messages)
        if isinstance(response, str):
            response = ai_message(
                response,
                response_metadata={
                    "model_name": self.model_name,
                    "model_provider": self.provider_name,
                },
            )
        if not isinstance(response, AIMessage):
            raise TypeError("script must return AIMessage or str")
        if "model_name" not in response.response_metadata:
            response = response.model_copy(
                update={
                    "response_metadata": {
                        **response.response_metadata,
                        "model_name": self.model_name,
                        "model_provider": self.provider_name,
                    }
                }
            )
        return response

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(
            generations=[ChatGeneration(message=self._next_message(messages))]
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        message = self._next_message(messages)
        content = message.content if isinstance(message.content, str) else str(message.content)
        tool_calls = list(getattr(message, "tool_calls", None) or [])
        if tool_calls:
            chunks = [
                {
                    "name": call["name"],
                    "args": json.dumps(call.get("args") or {}),
                    "id": call.get("id") or f"call-{index}",
                    "index": index,
                    "type": "tool_call_chunk",
                }
                for index, call in enumerate(tool_calls)
            ]
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=content,
                    tool_call_chunks=chunks,
                    usage_metadata=message.usage_metadata or None,
                    response_metadata=message.response_metadata,
                )
            )
            return

        # Emit two chunks so stream/privacy tests exercise chunk handling.
        half = max(1, len(content) // 2)
        pieces = [content[:half], content[half:]] if content else [""]
        for index, piece in enumerate(pieces):
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=piece,
                    usage_metadata=(
                        message.usage_metadata if index == len(pieces) - 1 else None
                    ),
                    response_metadata=message.response_metadata,
                )
            )


@contextmanager
def patched_scripted_models(script: Callable[..., Any]):
    """Patch both primary and fallback model builders with scripted models."""
    created: list[ScriptedChatModel] = []

    def factory(model_name: str) -> ScriptedChatModel:
        model = ScriptedChatModel(model_name=model_name, script=script)
        created.append(model)
        return model

    with patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
        with patch.object(supervisor, "build_chat_model", side_effect=factory):
            with patch.object(model_router, "build_chat_model", side_effect=factory):
                yield created


@dataclass
class ToolInvocation:
    provider: str
    tool_name: str
    arguments: dict[str, Any]


def _tool_result(value: Any) -> Any:
    if hasattr(value, "is_error") and hasattr(value, "content"):
        return value
    if isinstance(value, (dict, list)):
        return SimpleNamespace(
            is_error=False,
            structured_content=value,
            content=[SimpleNamespace(text=json.dumps(value))],
        )
    text = str(value)
    return SimpleNamespace(
        is_error=False,
        structured_content=None,
        content=[SimpleNamespace(text=text)],
    )


class FakeToolServer:
    """Replace external GitHub/Tavily execution while keeping real tool code."""

    def __init__(
        self,
        handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
    ):
        self.handlers = dict(handlers or {})
        self.calls: list[ToolInvocation] = []

    async def invoke(self, provider: str, tool_name: str, arguments: dict[str, Any]):
        self.calls.append(
            ToolInvocation(provider=provider, tool_name=tool_name, arguments=arguments)
        )
        handler = self.handlers.get(tool_name)
        if handler is not None:
            result = handler(arguments)
        else:
            result = DEFAULT_TOOL_RESULTS.get(
                tool_name, {"ok": True, "tool": tool_name}
            )
        if inspect.isawaitable(result):
            result = await result
        return _tool_result(result)

    def _patchers(self):
        async def execute_github_tool(
            *,
            user_id,
            integration_id,
            tool_name,
            arguments,
            redis=None,
        ):
            return await self.invoke("github", tool_name, arguments)

        async def execute_tool(
            *,
            server_url,
            tool_name,
            arguments,
            access_token,
        ):
            return await self.invoke("tavily", tool_name, arguments)

        return (
            patch.object(tool_factory, "execute_github_tool", execute_github_tool),
            patch.object(tool_factory, "execute_tool", execute_tool),
        )

    def install(self, monkeypatch) -> None:
        async def execute_github_tool(
            *, user_id, integration_id, tool_name, arguments, redis=None
        ):
            return await self.invoke("github", tool_name, arguments)

        async def execute_tool(
            *, server_url, tool_name, arguments, access_token
        ):
            return await self.invoke("tavily", tool_name, arguments)

        monkeypatch.setattr(tool_factory, "execute_github_tool", execute_github_tool)
        monkeypatch.setattr(tool_factory, "execute_tool", execute_tool)

    @contextmanager
    def patched(self):
        patchers = self._patchers()
        for patcher in patchers:
            patcher.start()
        try:
            yield self
        finally:
            for patcher in reversed(patchers):
                patcher.stop()


def build_tool(
    *,
    provider: str,
    mcp_tool_name: str,
    integration_id: str,
    integration_name: str | None = None,
):
    schema = TOOL_SCHEMAS.get(
        (provider, mcp_tool_name),
        {"type": "object", "properties": {}},
    )
    mcp_tool = SimpleNamespace(
        name=mcp_tool_name,
        description=f"Synthetic {provider} {mcp_tool_name} tool",
        input_schema=schema,
    )

    async def resolve_connection():
        return {
            "provider": provider,
            "id": UUID(integration_id),
            "user_id": UUID(int=1),
            "access_token": "synthetic-token",
            "server_url": "https://example.invalid/mcp",
        }

    return convert_mcp_tool(
        mcp_tool,
        resolve_connection,
        provider=provider,
        integration_id=integration_id,
        integration_name=integration_name or provider.title(),
    )


def build_tool_catalog(
    monkeypatch=None,
    server: FakeToolServer | None = None,
    *,
    include: tuple[str, ...] = (
        "list_issues",
        "search_issues",
        "create_issue",
        "tavily_search",
    ),
) -> tuple[dict[str, Any], FakeToolServer]:
    server = server or FakeToolServer()
    if monkeypatch is not None:
        server.install(monkeypatch)
    tools: dict[str, Any] = {}
    for logical_name in include:
        provider = "tavily" if logical_name == "tavily_search" else "github"
        integration_id = (
            "00000000-0000-0000-0000-000000000002"
            if provider == "tavily"
            else "00000000-0000-0000-0000-000000000001"
        )
        tools[logical_name] = build_tool(
            provider=provider,
            mcp_tool_name=logical_name,
            integration_id=integration_id,
            integration_name="Synthetic Demo",
        )
    return tools, server


def tool_logical_name(tool: Any | None) -> str:
    if tool is None:
        return "unknown"
    metadata = getattr(tool, "metadata", None) or {}
    return str(metadata.get("mcp_tool_name") or getattr(tool, "name", "unknown"))


@dataclass
class RecordedToolCall:
    id: str
    alias: str
    logical_name: str
    provider: str
    arguments: dict[str, Any]
    output: str | None = None
    status: str | None = None


@dataclass
class AgentRun:
    output: str
    messages: list[BaseMessage]
    tool_calls: list[RecordedToolCall]
    usage_events: list[dict[str, Any]]
    events: list[dict[str, Any]]
    model_requests: list[tuple[str, list[BaseMessage]]]
    model_calls: int
    pending_interrupts: list[Any]
    tokens: str = ""


def _extract_tool_calls(
    messages: list[BaseMessage],
    tools: list[Any],
) -> list[RecordedToolCall]:
    by_alias = {tool.name: tool for tool in tools}
    results = {
        message.tool_call_id: message
        for message in messages
        if isinstance(message, ToolMessage)
    }
    calls: list[RecordedToolCall] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in getattr(message, "tool_calls", None) or []:
            alias = str(call.get("name"))
            tool = by_alias.get(alias)
            metadata = getattr(tool, "metadata", None) or {}
            result = results.get(call.get("id"))
            calls.append(
                RecordedToolCall(
                    id=str(call.get("id")),
                    alias=alias,
                    logical_name=tool_logical_name(tool) if tool is not None else alias,
                    provider=str(metadata.get("provider") or ("builtin" if tool is None else "unknown")),
                    arguments=dict(call.get("args") or {}),
                    output=(
                        result.content
                        if result is not None and isinstance(result.content, str)
                        else None
                    ),
                    status=getattr(result, "status", None) if result else None,
                )
            )
    return calls


def _final_output(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


@asynccontextmanager
async def open_scripted_agent(
    script: Callable[..., Any],
    *,
    tools: list[Any] | None = None,
    query: str | None = None,
    memory_context: str | None = None,
    store: Any = None,
    checkpointer: Any = None,
):
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.store.memory import InMemoryStore

    with patched_scripted_models(script) as models:
        agent = supervisor.create_agent(
            checkpointer or MemorySaver(),
            list(tools or []),
            query=query,
            memory_context=memory_context,
            store=store if store is not None else InMemoryStore(),
        )
        yield agent, models


def _eval_callbacks(case_id: str) -> list[Any] | None:
    if os.getenv("EVAL_TRACING") != "1":
        return None
    from deepeval.integrations.langchain import CallbackHandler

    return [
        CallbackHandler(
            name=f"agentos-eval:{case_id}",
            tags=["synthetic", "agentos-eval"],
            metadata={"synthetic": True},
        )
    ]


async def collect_run(
    agent: Any,
    models: list[ScriptedChatModel],
    tools: list[Any],
    *,
    message: str,
    thread_id: str | None = None,
    resume: dict[str, Any] | None = None,
    case_id: str = "eval",
) -> AgentRun:
    thread_id = thread_id or str(uuid4())
    events: list[dict[str, Any]] = []
    callbacks = _eval_callbacks(case_id)
    async for event in stream_chat(
        agent,
        message,
        thread_id,
        resume=resume,
        callbacks=callbacks,
    ):
        events.append(event)

    state = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    messages = list(state.values.get("messages", []))
    pending_interrupts = [
        interrupt for task in state.tasks for interrupt in task.interrupts
    ]
    model_requests = [
        (model.model_name, request)
        for model in models
        for request in model.requests
    ]
    return AgentRun(
        output=_final_output(messages),
        messages=messages,
        tool_calls=_extract_tool_calls(messages, tools),
        usage_events=[event for event in events if event.get("type") == "usage"],
        events=events,
        model_requests=model_requests,
        model_calls=sum(model.call_count for model in models),
        pending_interrupts=pending_interrupts,
        tokens="".join(
            str(event.get("content") or "")
            for event in events
            if event.get("type") == "token"
        ),
    )


async def run_scripted(
    script: Callable[..., Any],
    *,
    message: str,
    tools: list[Any] | None = None,
    query: str | None = None,
    memory_context: str | None = None,
    store: Any = None,
    case_id: str = "eval",
) -> AgentRun:
    async with open_scripted_agent(
        script,
        tools=tools,
        query=query if query is not None else message,
        memory_context=memory_context,
        store=store,
    ) as (agent, models):
        return await collect_run(
            agent,
            models,
            list(tools or []),
            message=message,
            case_id=case_id,
        )


class _RecordingBroker:
    def __init__(self):
        self.events: list[Any] = []

    async def publish(self, thread_id: str, event: Any, run_id: str):
        self.events.append(event)
        return event


class _FakeRunManager:
    def __init__(self):
        self.last_run = SimpleNamespace(partial_response=None)

    async def get_run(self, run_id):
        return self.last_run

    def is_locally_cancel_requested(self, run_id):
        return False

    async def is_cancel_requested(self, run_id):
        return False


class _FakeSession:
    def __init__(self):
        self.run = SimpleNamespace(partial_response=None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    def add(self, value):
        return None

    async def flush(self):
        return None

    async def commit(self):
        return None

    async def refresh(self, value):
        return None

    async def get(self, model, key):
        return self.run

    async def execute(self, statement, *args, **kwargs):
        return SimpleNamespace(
            scalar_one_or_none=lambda: None,
            scalars=lambda: SimpleNamespace(all=lambda: []),
        )


@dataclass
class ProtocolRun:
    run: AgentRun
    persisted_messages: list[dict[str, Any]]
    broker_events: list[Any]
    usage_enqueued: list[dict[str, Any]]
    user_id: UUID
    thread_id: str
    memory: Any = None


async def run_protocol_scripted(
    monkeypatch,
    script: Callable[..., Any],
    *,
    message: str,
    tools: list[Any] | None = None,
    store: Any = None,
    user_id: UUID | None = None,
    thread_id: str | None = None,
    case_id: str = "protocol-eval",
) -> ProtocolRun:
    """Run real AgentProtocolService._execute with DB/outbox boundaries faked."""
    import modules.agent_protocol.services as services
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.store.memory import InMemoryStore

    tools = list(tools or [])
    persisted: list[dict[str, Any]] = []
    usage_enqueued: list[dict[str, Any]] = []
    broker = _RecordingBroker()

    async def fake_build_tools(**kwargs):
        return tools

    async def fake_save_message(
        *,
        db,
        conversation_id,
        role,
        content,
        run_id=None,
    ):
        persisted.append(
            {
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
                "run_id": run_id,
            }
        )
        return SimpleNamespace(content=content)

    async def fake_enqueue_usage_event(**kwargs):
        usage_enqueued.append(dict(kwargs))

    fake_store = store if store is not None else InMemoryStore()
    effective_user_id = user_id or uuid4()
    effective_thread_id = thread_id or str(uuid4())
    service = AgentProtocolService(
        agent=None,
        run_manager=_FakeRunManager(),
        event_broker=broker,
        checkpointer=MemorySaver(),
        store=fake_store,
    )
    monkeypatch.setattr(services, "build_user_integration_tools", fake_build_tools)
    monkeypatch.setattr(services, "AsyncSessionLocal", _FakeSession)
    monkeypatch.setattr(services, "save_message", fake_save_message)
    monkeypatch.setattr(services, "enqueue_usage_event", fake_enqueue_usage_event)

    with patched_scripted_models(script) as models:
        await service._execute(
            run_id=uuid4(),
            thread_id=effective_thread_id,
            message=message,
            user_id=effective_user_id,
        )

    run = AgentRun(
        output=next(
            (
                item["content"]
                for item in reversed(persisted)
                if item["role"] == "assistant"
            ),
            "",
        ),
        messages=[],
        tool_calls=[],
        usage_events=[],
        events=[],
        model_requests=[
            (model.model_name, request)
            for model in models
            for request in model.requests
        ],
        model_calls=sum(model.call_count for model in models),
        pending_interrupts=[],
    )
    return ProtocolRun(
        run=run,
        persisted_messages=persisted,
        broker_events=broker.events,
        usage_enqueued=usage_enqueued,
        user_id=effective_user_id,
        thread_id=effective_thread_id,
        memory=service.memory,
    )
