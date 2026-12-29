import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    Runtime,
)
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.store.memory import InMemoryStore
from sqlalchemy import select

from agents.context_management import build_pii_summarizer
from db.session import AsyncSessionLocal
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.models import User
from modules.chat.models import Message
from modules.chat.services import stream_chat
from modules.conversations.models import Conversation
from modules.privacy.middleware import (
    PIIModelGuardMiddleware,
    PrivacyPolicyBlockedError,
)
from modules.privacy.policy import PIIPolicyEngine
from modules.privacy.schemas import PolicyAction, PolicyContext, PolicyDecision
from modules.privacy.service import PrivacyService, privacy_service
from modules.runs.manager import RunManager


class FakeEventBroker:
    def __init__(self):
        self.events = []

    async def publish(self, thread_id, event, run_id):
        self.events.append(event)
        return event


def make_request(messages, system_text="system"):
    model = FakeListChatModel(responses=["ok"])
    return ModelRequest(
        model=model,
        messages=messages,
        system_message=SystemMessage(content=system_text),
        tools=[],
        state={"messages": messages},
        runtime=Runtime(store=InMemoryStore()),
    )


@pytest.mark.asyncio
async def test_model_guard_redacts_request_and_restores_scoped_response(
    caplog,
):
    captured = {}
    middleware = PIIModelGuardMiddleware(privacy_service)

    async def handler(request):
        captured["system"] = request.system_message.content
        captured["messages"] = [message.content for message in request.messages]
        captured["tool_calls"] = [
            call
            for message in request.messages
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        return ModelResponse(
            result=[
                AIMessage(
                    content="Contact john@example.com about 2345 6789 0123"
                )
            ]
        )

    request = make_request(
        [
            HumanMessage(
                content="Email john@example.com and Aadhaar 2345 6789 0123"
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup",
                        "args": {"email": "john@example.com"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            ),
        ],
        system_text="system prompt john@example.com",
    )
    with caplog.at_level(logging.INFO):
        response = await middleware.awrap_model_call(request, handler)

    assert "john@example.com" not in captured["system"]
    assert any("john@example.com" not in content for content in captured["messages"])
    assert all("2345 6789 0123" not in content for content in captured["messages"])
    assert captured["tool_calls"]
    assert "john@example.com" not in repr(captured["tool_calls"])
    # Assistant response privacy check masks contact/high-risk identifiers by default.
    response_text = response.result[0].content
    assert "2345 6789 0123" not in response_text
    assert "john@example.com" not in response_text
    assert "[REDACTED_EMAIL_ADDRESS]" in response_text
    assert "[REDACTED_AADHAAR_NUMBER]" in response_text
    assert "pii_detected" in caplog.text
    assert "john@example.com" not in caplog.text
    assert "2345 6789 0123" not in caplog.text


@pytest.mark.asyncio
async def test_placeholder_mapping_is_scoped_per_model_call():
    seen = []
    middleware = PIIModelGuardMiddleware(privacy_service)

    async def handler(request):
        seen.append([message.content for message in request.messages])
        return ModelResponse(result=[AIMessage(content="ok")])

    for _ in range(2):
        await middleware.awrap_model_call(
            make_request([HumanMessage(content="Email john@example.com")]),
            handler,
        )
    assert seen[0][0] == seen[1][0]
    assert "john@example.com" not in seen[0][0]
    assert "[EMAIL_ADDRESS_1]" in seen[0][0]


@pytest.mark.asyncio
async def test_authorized_purpose_exception_only_allows_bound_entity():
    captured = {}
    middleware = PIIModelGuardMiddleware(
        privacy_service,
        authorized_purpose="summarize_user_email",
        authorized_entities=frozenset({"EMAIL_ADDRESS"}),
    )

    async def handler(request):
        captured["content"] = request.messages[0].content
        return ModelResponse(result=[AIMessage(content="ok")])

    await middleware.awrap_model_call(
        make_request(
            [
                HumanMessage(
                    content="Summarize this email from john@example.com about Aadhaar 2345 6789 0123"
                )
            ]
        ),
        handler,
    )
    assert "john@example.com" in captured["content"]
    assert "2345 6789 0123" not in captured["content"]


@pytest.mark.asyncio
async def test_blocked_policy_prevents_model_call():
    class BlockingPolicy(PIIPolicyEngine):
        def evaluate(self, detection, context=None):
            return PolicyDecision(
                detection=detection,
                action=PolicyAction.BLOCK,
                reason="test_block",
            )

    service = PrivacyService(policy=BlockingPolicy())
    middleware = PIIModelGuardMiddleware(service)
    called = {"handler": False}

    async def handler(request):
        called["handler"] = True
        return ModelResponse(result=[AIMessage(content="ok")])

    with pytest.raises(PrivacyPolicyBlockedError):
        await middleware.awrap_model_call(
            make_request([HumanMessage(content="Email john@example.com")]),
            handler,
        )
    assert called["handler"] is False


@pytest.mark.asyncio
async def test_privacy_scan_failure_fails_closed_for_llm_request(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("detector down")

    monkeypatch.setattr(privacy_service.detector, "detect", fail)
    captured = {}
    middleware = PIIModelGuardMiddleware(privacy_service)

    async def handler(request):
        captured["content"] = request.messages[0].content
        return ModelResponse(result=[AIMessage(content="ok")])

    await middleware.awrap_model_call(
        make_request([HumanMessage(content="Email john@example.com")]),
        handler,
    )
    assert "john@example.com" not in captured["content"]
    assert "PRIVACY_SCAN_UNAVAILABLE" in captured["content"]


@pytest.mark.asyncio
async def test_summarizer_prompt_redacts_pii(monkeypatch):
    captured = {}

    class FakeModel:
        async def ainvoke(self, prompt):
            captured["prompt"] = prompt
            return SimpleNamespace(text="summary")

    summarizer = build_pii_summarizer(FakeModel())
    result = await summarizer(
        [
            HumanMessage(
                content="User email is john@example.com and Aadhaar 2345 6789 0123"
            )
        ]
    )
    assert result == "summary"
    assert "john@example.com" not in captured["prompt"]
    assert "2345 6789 0123" not in captured["prompt"]
    assert "[REDACTED_EMAIL_ADDRESS]" in captured["prompt"]
    assert "[REDACTED_AADHAAR_NUMBER]" in captured["prompt"]


@pytest.mark.asyncio
async def test_stream_chat_redacts_assistant_tokens():
    class FakeAgent:
        async def astream_events(self, *args, **kwargs):
            yield {
                "event": "on_chat_model_stream",
                "name": "agentos-supervisor",
                "run_id": "model-1",
                "data": {
                    "chunk": SimpleNamespace(
                        content="Your PAN is ABCPD1234E and email a@b.com"
                    )
                },
            }

    events = [
        event
        async for event in stream_chat(
            agent=FakeAgent(),
            message="show details",
            thread_id="thread-1",
        )
    ]
    tokens = [event["content"] for event in events if event["type"] == "token"]
    assert tokens
    assert "ABCPD1234E" not in "".join(tokens)
    assert "a@b.com" not in "".join(tokens)
    assert "[REDACTED_PAN_NUMBER]" in "".join(tokens)


def test_supervisor_wires_pii_guard_without_breaking_middleware(monkeypatch):
    from agents import model_router, supervisor
    from langchain_openrouter import ChatOpenRouter
    from modules.privacy.middleware import PIIModelGuardMiddleware

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    model = ChatOpenRouter(model="google/gemini-3.8-flash", temperature=0)
    monkeypatch.setattr(supervisor, "build_chat_model", lambda _name: model)
    monkeypatch.setattr(model_router, "build_chat_model", lambda _name: model)
    captured = {}

    def fake_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(supervisor, "create_deep_agent", fake_create_deep_agent)
    supervisor.create_agent(checkpointer=Mock(), query="hello")

    middleware_names = [type(item).__name__ for item in captured["middleware"]]
    assert "PIIModelGuardMiddleware" in middleware_names
    assert "ToolRetryMiddleware" in middleware_names
    for subagent in captured["subagents"]:
        names = [type(item).__name__ for item in subagent["middleware"]]
        assert "PIIModelGuardMiddleware" in names
        assert "ToolRetryMiddleware" in names


@pytest.mark.asyncio
async def test_agent_protocol_execution_redacts_incoming_and_assistant_pii(
    monkeypatch,
    caplog,
):
    class FakeAgent:
        async def aget_state(self, config):
            return SimpleNamespace(tasks=[])

    async def fake_stream_chat(agent, message, thread_id, resume=None):
        yield {
            "type": "token",
            "content": "Here is the identifier ABCPD1234E.",
        }
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        Mock(return_value=FakeAgent()),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    async with AsyncSessionLocal() as db:
        user = User(
            email=f"privacy-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()
        conversation = Conversation(user_id=user.id, title="Privacy")
        db.add(conversation)
        await db.commit()
        await db.refresh(user)
        await db.refresh(conversation)
        user_id = user.id
        conversation_id = conversation.id

    manager = RunManager()
    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=FakeEventBroker(),
        checkpointer=object(),
    )
    try:
        run = await manager.create_run(conversation_id)
        await manager.start_run(run.id)
        with caplog.at_level(logging.INFO):
            await service._execute(
                run_id=run.id,
                thread_id=str(conversation_id),
                message="My Aadhaar is 2345 6789 0123. Show my PAN ABCPD1234E.",
                user_id=user_id,
            )
        async with AsyncSessionLocal() as db:
            rows = (
                await db.execute(
                    select(Message).where(
                        Message.conversation_id == conversation_id,
                        Message.role == "assistant",
                    )
                )
            ).scalars().all()
        assert rows
        assert "ABCPD1234E" not in rows[-1].content
        assert "REDACTED_PAN_NUMBER" in rows[-1].content
        assert "2345 6789 0123" not in caplog.text
        assert "ABCPD1234E" not in caplog.text
    finally:
        async with AsyncSessionLocal() as db:
            stored_user = await db.get(User, user_id)
            if stored_user is not None:
                await db.delete(stored_user)
                await db.commit()
