from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    Runtime,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openrouter import ChatOpenRouter
from langgraph.store.memory import InMemoryStore

from agents.context_management import (
    AGENTOS_SUMMARY_PROMPT,
    build_summarization_middleware,
    resolve_context_budget,
)
from core.config import settings


class MemoryBackend:
    artifacts_root = "/"

    def __init__(self):
        self.files: dict[str, str] = {}

    async def adownload_files(self, paths):
        return [
            SimpleNamespace(
                path=path,
                content=(
                    self.files[path].encode()
                    if path in self.files
                    else None
                ),
                error=None,
            )
            for path in paths
        ]

    async def awrite(self, path, content):
        self.files[path] = content
        return SimpleNamespace(path=path, error=None)

    async def aedit(self, path, old_string, new_string):
        self.files[path] = self.files.get(path, "").replace(
            old_string, new_string, 1
        )
        return SimpleNamespace(path=path, error=None)


def make_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return ChatOpenRouter(model="google/gemini-3.8-flash", temperature=0)


def make_request(model, messages):
    return ModelRequest(
        model=model,
        messages=messages,
        system_message=SystemMessage(content="system"),
        tools=[],
        state={"messages": messages},
        runtime=Runtime(store=InMemoryStore()),
    )


def test_resolve_context_budget_prefers_override_then_model_profile(
    monkeypatch,
):
    model = make_model(monkeypatch)
    assert resolve_context_budget(model) == 1_048_576

    monkeypatch.setattr(settings, "context_token_budget", 50_000)
    assert resolve_context_budget(model) == 50_000


def test_build_summarization_middleware_uses_configured_limits(monkeypatch):
    model = make_model(monkeypatch)
    monkeypatch.setattr(settings, "context_token_budget", 10_000)
    monkeypatch.setattr(settings, "summarization_trigger_fraction", 0.8)
    monkeypatch.setattr(settings, "summarization_keep_messages", 5)
    monkeypatch.setattr(settings, "summarization_input_token_budget", 1500)
    monkeypatch.setattr(settings, "summarization_max_tokens", 1234)

    middleware = build_summarization_middleware(model, MemoryBackend())

    assert middleware is not None
    assert middleware.name == "SummarizationMiddleware"
    assert middleware._lc_helper._trigger_clauses == [{"tokens": 8000}]
    assert middleware._lc_helper.keep == ("messages", 5)
    assert middleware._lc_helper.trim_tokens_to_summarize == 1500
    assert middleware._lc_helper._summary_chat_model.max_tokens == 1234
    assert middleware._max_arg_length == settings.summarization_truncate_args_max_chars
    assert "OBJECTIVE" in middleware._lc_helper.summary_prompt
    assert "APPROVAL_STATE" in middleware._lc_helper.summary_prompt
    assert "chain-of-thought" in middleware._lc_helper.summary_prompt.lower()
    assert "credentials" in middleware._lc_helper.summary_prompt.lower()


def test_build_summarization_middleware_can_be_disabled(monkeypatch):
    model = make_model(monkeypatch)
    monkeypatch.setattr(settings, "context_summarization_enabled", False)
    assert build_summarization_middleware(model, MemoryBackend()) is None


@pytest.mark.asyncio
async def test_summarization_triggers_preserves_recent_and_offloads_history(
    monkeypatch,
):
    model = make_model(monkeypatch)
    backend = MemoryBackend()
    seen_summary_input = []

    async def fake_summarizer(messages):
        seen_summary_input.extend(messages)
        return "## OBJECTIVE\nKeep working on the task\n## DECISIONS\nUse Postgres"

    middleware = build_summarization_middleware(model, backend)
    assert middleware is not None

    # Rebuild with test trigger/keep and deterministic summarizer.
    from deepagents.middleware.summarization import SummarizationMiddleware

    from agents.context_management import AGENTOS_SUMMARY_PROMPT

    middleware = SummarizationMiddleware(
        model=model,
        backend=backend,
        trigger=("tokens", 10),
        keep=("messages", 2),
        summary_prompt=AGENTOS_SUMMARY_PROMPT,
        summarizer=fake_summarizer,
    )
    messages = [
        HumanMessage(content="Original goal: build an API. " * 10),
        AIMessage(content="Decision: use FastAPI. " * 10),
        ToolMessage(
            content="Tool evidence with source https://example.com/source",
            tool_call_id="call-1",
            name="search",
        ),
        HumanMessage(content="Latest follow-up"),
        AIMessage(content="Latest answer"),
    ]
    request = make_request(model, messages)
    handler_messages = []

    async def handler(req):
        handler_messages.extend(req.messages)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await middleware.awrap_model_call(request, handler)

    assert seen_summary_input
    assert all(message.content != "Latest follow-up" for message in seen_summary_input)
    assert len(handler_messages) == 3
    assert handler_messages[0].additional_kwargs.get("lc_source") == "summarization"
    assert "Use Postgres" in handler_messages[0].content
    assert "OBJECTIVE" in handler_messages[0].content
    assert handler_messages[1].content == "Latest follow-up"
    assert handler_messages[2].content == "Latest answer"

    event = result.command.update["_summarization_event"]
    assert event["cutoff_index"] == 3
    assert event["summary_message"].content
    assert event["file_path"] is not None
    offloaded = backend.files[event["file_path"]]
    assert "Original goal: build an API" in offloaded
    assert "https://example.com/source" in offloaded


def test_create_agent_wires_summarization_memory_and_store(monkeypatch):
    from agents import model_router, supervisor
    from deepagents.middleware.summarization import SummarizationMiddleware
    from langgraph.store.memory import InMemoryStore

    model = make_model(monkeypatch)
    monkeypatch.setattr(supervisor, "build_chat_model", lambda _name: model)
    monkeypatch.setattr(model_router, "build_chat_model", lambda _name: model)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(supervisor, "create_deep_agent", fake_create_deep_agent)
    store = InMemoryStore()
    supervisor.create_agent(
        checkpointer=Mock(),
        query="hello",
        memory_context="<user_memory>\n- [preference] I prefer Python\n</user_memory>",
        store=store,
    )

    assert captured["store"] is store
    assert "I prefer Python" in captured["system_prompt"]
    assert any(
        isinstance(middleware, SummarizationMiddleware)
        for middleware in captured["middleware"]
    )
    for subagent in captured["subagents"]:
        assert "I prefer Python" in subagent["system_prompt"]
        assert any(
            isinstance(middleware, SummarizationMiddleware)
            for middleware in subagent["middleware"]
        )


@pytest.mark.asyncio
async def test_summarization_error_propagates_without_mutating_history(
    monkeypatch,
):
    model = make_model(monkeypatch)
    from deepagents.middleware.summarization import SummarizationMiddleware

    from agents.context_management import AGENTOS_SUMMARY_PROMPT

    async def failing_summarizer(messages):
        raise RuntimeError("summary model unavailable")

    middleware = SummarizationMiddleware(
        model=model,
        backend=MemoryBackend(),
        trigger=("tokens", 10),
        keep=("messages", 2),
        summary_prompt=AGENTOS_SUMMARY_PROMPT,
        summarizer=failing_summarizer,
    )
    messages = [
        HumanMessage(content="old message one " * 20),
        AIMessage(content="old answer " * 20),
        HumanMessage(content="recent"),
    ]
    original = [message.content for message in messages]
    handler_calls = {"n": 0}

    async def handler(req):
        handler_calls["n"] += 1
        return ModelResponse(result=[AIMessage(content="done")])

    with pytest.raises(RuntimeError, match="summary model unavailable"):
        await middleware.awrap_model_call(make_request(model, messages), handler)

    assert handler_calls["n"] == 0
    assert [message.content for message in messages] == original
