import asyncio
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import agents.model_router as model_router
import agents.supervisor as supervisor
from core.security import create_access_token
from db.session import get_db
from evals.harness import ScriptedChatModel, ai_message, build_tool_catalog
from modules.agent_protocol.router import router as agent_protocol_router
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.models import User
from modules.chat.models import Message
from modules.chat.router import router as chat_router
from modules.conversations.models import Conversation
from modules.outbox.handlers import build_outbox_dispatcher
from modules.outbox.models import OutboxEvent
from modules.outbox.worker import OutboxWorker
from modules.runs.manager import RunStatus
from modules.runs.models import Run, ToolApproval


class InMemoryEventBroker:
    def __init__(self):
        self.events_by_run = {}
        self.dedupe_by_run = {}
        self.condition = asyncio.Condition()

    def _get(self, thread_id, run_id):
        return self.events_by_run.setdefault((str(thread_id), str(run_id)), [])

    @staticmethod
    def _is_terminal(event):
        return (
            event.method == "lifecycle"
            and not event.params.namespace
            and event.params.data.get("event")
            in {"completed", "failed", "interrupted"}
        )

    async def publish(
        self,
        thread_id,
        event,
        run_id,
        *,
        event_id=None,
        dedupe_key=None,
        dedupe_ttl_seconds=None,
    ):
        async with self.condition:
            key = (str(thread_id), str(run_id))
            events = self._get(thread_id, run_id)
            dedupes = self.dedupe_by_run.setdefault(key, {})
            stable_event_id = event_id or event.event_id
            dedupe_keys = []
            if dedupe_key is not None:
                dedupe_keys.append(f"dedupe:{dedupe_key}")
            if stable_event_id is not None:
                dedupe_keys.append(f"event:{stable_event_id}")
            for dedupe in dedupe_keys:
                if dedupe in dedupes:
                    return dedupes[dedupe]
            seq = events[-1].seq + 1 if events else 1
            stored = event.model_copy(
                update={
                    "seq": seq,
                    "event_id": stable_event_id or str(uuid4()),
                }
            )
            events.append(stored)
            for dedupe in dedupe_keys:
                dedupes[dedupe] = stored
            self.condition.notify_all()
            return stored

    async def subscribe(self, thread_id, run_id, since=0):
        cursor = since
        key = (str(thread_id), str(run_id))
        while True:
            async with self.condition:
                while True:
                    events = self.events_by_run.get(key, [])
                    pending = [event for event in events if event.seq > cursor]
                    if pending:
                        break
                    if events and self._is_terminal(events[-1]):
                        return
                    await self.condition.wait()
            for event in pending:
                cursor = event.seq
                yield event
                if self._is_terminal(event):
                    return


@contextmanager
def single_model_provider(model):
    def factory(model_name):
        return model

    with patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
        with patch.object(supervisor, "build_chat_model", side_effect=factory):
            with patch.object(model_router, "build_chat_model", side_effect=factory):
                yield


@pytest_asyncio.fixture
async def e2e_db(test_engine):
    return async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


@pytest_asyncio.fixture
async def e2e_actors(e2e_db):
    async with e2e_db() as db:
        owner = User(
            email=f"e2e-owner-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        stranger = User(
            email=f"e2e-stranger-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add_all([owner, stranger])
        await db.flush()
        conversation = Conversation(user_id=owner.id, title="E2E Conversation")
        db.add(conversation)
        await db.commit()
        await db.refresh(owner)
        await db.refresh(stranger)
        await db.refresh(conversation)
        actors = SimpleNamespace(
            owner_id=owner.id,
            owner_token=create_access_token(str(owner.id)),
            stranger_id=stranger.id,
            stranger_token=create_access_token(str(stranger.id)),
            conversation_id=conversation.id,
        )
    yield actors
    async with e2e_db() as db:
        run_ids = (
            await db.execute(
                select(Run.id).where(Run.thread_id == actors.conversation_id)
            )
        ).scalars().all()
        if run_ids:
            await db.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id.in_(run_ids))
            )
        await db.execute(
            delete(OutboxEvent).where(
                OutboxEvent.aggregate_id.in_(
                    [actors.owner_id, actors.stranger_id]
                )
            )
        )
        for user_id in (actors.owner_id, actors.stranger_id):
            user = await db.get(User, user_id)
            if user is not None:
                await db.delete(user)
        await db.commit()


def auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


async def wait_for_run_status(e2e_db, run_id, expected, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        async with e2e_db() as db:
            run = await db.get(Run, run_id)
            if run is not None and run.status in expected:
                return run
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"Run {run_id} did not reach {expected}; "
                f"last={run.status if run else None}; error={getattr(run, 'error', None)}"
            )
        await asyncio.sleep(0.02)


async def drain_outbox(worker, *, rounds=20):
    total = 0
    for _ in range(rounds):
        processed = await worker.process_batch()
        total += processed
        if processed == 0:
            return total
        await asyncio.sleep(0)
    return total


def parse_sse(text):
    events = []
    ids = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        data_lines = []
        for line in block.splitlines():
            if line.startswith("id: "):
                ids.append(int(line[4:]))
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return ids, events


@pytest.mark.asyncio
async def test_authenticated_chat_http_uses_real_graph_with_scripted_model(
    e2e_db,
    e2e_actors,
    monkeypatch,
):
    import modules.agent_protocol.services as protocol_services
    import modules.runs.manager as run_manager_module
    import modules.usage.services as usage_services

    for target in (
        "modules.runs.manager.AsyncSessionLocal",
        "modules.agent_protocol.services.AsyncSessionLocal",
        "modules.idempotency.store.AsyncSessionLocal",
        "modules.usage.services.AsyncSessionLocal",
    ):
        module_name, attr = target.rsplit(".", 1)
        module = __import__(module_name, fromlist=[attr])
        monkeypatch.setattr(module, attr, e2e_db)

    broker = InMemoryEventBroker()
    app = FastAPI()
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(agent_protocol_router, prefix="/api/v1")

    async def override_get_db():
        async with e2e_db() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    model = ScriptedChatModel(
        model_name="scripted-chat",
        script=lambda name, index, messages: ai_message(
            "Synthetic chat response from the real graph."
        ),
    )
    with single_model_provider(model):
        app.state.agent = supervisor.create_agent(
            MemorySaver(),
            [],
            query="Say hello",
            store=InMemoryStore(),
        )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/v1/chat",
            headers=auth_headers(e2e_actors.owner_token),
            json={
                "conversation_id": str(e2e_actors.conversation_id),
                "message": "Say hello in a synthetic way.",
            },
        )
        stranger_response = await client.post(
            "/api/v1/chat",
            headers=auth_headers(e2e_actors.stranger_token),
            json={
                "conversation_id": str(e2e_actors.conversation_id),
                "message": "Should not be allowed.",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "response": "Synthetic chat response from the real graph."
    }
    assert stranger_response.status_code == 404
    assert model.call_count == 1


@pytest.mark.asyncio
async def test_http_sse_approval_tool_pii_and_ordering_end_to_end(
    e2e_db,
    e2e_actors,
    monkeypatch,
):
    for target in (
        "modules.runs.manager.AsyncSessionLocal",
        "modules.agent_protocol.services.AsyncSessionLocal",
        "modules.idempotency.store.AsyncSessionLocal",
        "modules.outbox.handlers.AsyncSessionLocal",
        "modules.usage.services.AsyncSessionLocal",
    ):
        module_name, attr = target.rsplit(".", 1)
        module = __import__(module_name, fromlist=[attr])
        monkeypatch.setattr(module, attr, e2e_db)

    tools, tool_server = build_tool_catalog(
        monkeypatch,
        include=("create_issue",),
    )
    create_issue_tool = tools["create_issue"]
    broker = InMemoryEventBroker()
    app = FastAPI()
    app.include_router(agent_protocol_router, prefix="/api/v1")

    async def override_get_db():
        async with e2e_db() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db

    final_text = (
        "A" * 20
        + "eval.user@example.test"
        + " and Aadhaar 2345 6789 0123."
    )

    def script(model_name, index, messages):
        if index == 0:
            return ai_message(
                "",
                tool_calls=[
                    {
                        "name": create_issue_tool.name,
                        "args": {
                            "repo": "synthetic-demo",
                            "title": "SSE E2E approval",
                            "body": "Synthetic body.",
                        },
                        "id": "call-sse-1",
                        "type": "tool_call",
                    }
                ],
            )
        return ai_message(final_text)

    model = ScriptedChatModel(
        model_name="scripted-e2e",
        script=script,
    )
    manager = _make_run_manager()
    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=broker,
        checkpointer=MemorySaver(),
        outbox_enabled=True,
        store=InMemoryStore(),
    )
    dispatcher = build_outbox_dispatcher(
        agent_protocol_service=service,
        run_manager=manager,
        event_broker=broker,
        redis=None,
    )
    worker = OutboxWorker(dispatcher, session_factory=e2e_db)
    app.state.agent_protocol_service = service
    app.state.run_manager = manager
    app.state.event_broker = broker

    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        AsyncMock(return_value=[create_issue_tool]),
    )

    with single_model_provider(model):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            start = await client.post(
                f"/api/v1/agent-protocol/threads/{e2e_actors.conversation_id}/runs",
                headers=auth_headers(e2e_actors.owner_token),
                json={
                    "id": 1,
                    "method": "run.start",
                    "params": {
                        "assistantId": "agentos-supervisor",
                        "input": {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Create a synthetic GitHub issue.",
                                }
                            ]
                        },
                    },
                },
            )
            assert start.status_code == 202
            run_id = start.json()["result"]["runId"]
            await wait_for_run_status(
                e2e_db,
                __import__("uuid").UUID(run_id),
                {RunStatus.WAITING_APPROVAL.value},
            )
            await drain_outbox(worker)

            approvals_response = await client.get(
                f"/api/v1/agent-protocol/threads/{e2e_actors.conversation_id}"
                f"/runs/{run_id}/approvals",
                headers=auth_headers(e2e_actors.owner_token),
            )
            assert approvals_response.status_code == 200
            approvals = approvals_response.json()["approvals"]
            assert len(approvals) == 1
            assert approvals[0]["status"] == "pending"
            approval_id = approvals[0]["approval_id"]
            assert tool_server.calls == []

            approve = await client.post(
                f"/api/v1/agent-protocol/threads/{e2e_actors.conversation_id}"
                f"/runs/{run_id}/approvals/{approval_id}",
                headers=auth_headers(e2e_actors.owner_token),
                json={"decision": "approve"},
            )
            assert approve.status_code == 200
            assert approve.json()["status"] == "approved"
            await wait_for_run_status(
                e2e_db,
                __import__("uuid").UUID(run_id),
                {RunStatus.COMPLETED.value},
            )
            await drain_outbox(worker)

            sse = await client.get(
                f"/api/v1/agent-protocol/threads/{e2e_actors.conversation_id}"
                f"/runs/{run_id}/events",
                headers=auth_headers(e2e_actors.owner_token),
            )

    assert sse.status_code == 200
    assert sse.headers["content-type"].startswith("text/event-stream")
    assert len(tool_server.calls) == 1
    assert tool_server.calls[0].tool_name == "create_issue"
    assert tool_server.calls[0].arguments["title"] == "SSE E2E approval"

    ids, events = parse_sse(sse.text)
    assert ids == list(range(1, len(ids) + 1))
    assert events

    def data(event):
        return event["params"]["data"]

    lifecycle = [
        data(event).get("event")
        for event in events
        if event["method"] == "lifecycle"
    ]
    assert lifecycle[-1] == "completed"
    assert "waiting_approval" in lifecycle

    activity_types = [
        data(event).get("type")
        for event in events
        if event["method"] == "activity"
    ]
    assert "approval_required" in activity_types
    assert "approval_resolved" in activity_types
    assert activity_types.index("tool_start") < activity_types.index("tool_end")

    message_events = [data(event) for event in events if event["method"] == "messages"]
    message_types = [item.get("event") for item in message_events]
    assert message_types[0] == "message-start"
    assert message_types[-1] == "message-finish"
    token_text = "".join(
        item["delta"]["text"]
        for item in message_events
        if item.get("event") == "content-block-delta"
    )
    assert token_text
    assert "eval.user@example.test" not in sse.text
    assert "2345 6789 0123" not in sse.text
    assert "eval.user@example.test" not in token_text
    assert "2345 6789 0123" not in token_text
    assert "[REDACTED_EMAIL_ADDRESS]" in token_text
    assert "[REDACTED_AADHAAR_NUMBER]" in token_text

    # Event ordering: approval gate before tool execution; completion last.
    events_with_indices = list(enumerate(events))
    approval_required_index = next(
        index for index, event in events_with_indices
        if data(event).get("type") == "approval_required"
    )
    approval_resolved_index = next(
        index for index, event in events_with_indices
        if data(event).get("type") == "approval_resolved"
    )
    tool_start_index = next(
        index for index, event in events_with_indices
        if data(event).get("type") == "tool_start"
    )
    waiting_index = next(
        index for index, event in events_with_indices
        if event["method"] == "lifecycle"
        and data(event).get("event") == "waiting_approval"
    )
    assert approval_required_index < waiting_index < approval_resolved_index < tool_start_index
    content_finish_index = next(
        index for index, event in events_with_indices
        if data(event).get("event") == "content-block-finish"
    )
    message_finish_index = next(
        index for index, event in events_with_indices
        if data(event).get("event") == "message-finish"
    )
    activity_end_index = next(
        index for index, event in events_with_indices
        if data(event).get("type") == "activity_end"
    )
    completed_index = len(events) - 1
    assert content_finish_index < message_finish_index < activity_end_index < completed_index
    assert data(events[-1]).get("event") == "completed"

    async with e2e_db() as db:
        assistant = await db.scalar(
            select(Message).where(
                Message.conversation_id == e2e_actors.conversation_id,
                Message.role == "assistant",
            )
        )
        stored_approval = await db.get(
            ToolApproval, __import__("uuid").UUID(approval_id)
        )
    assert assistant is not None
    assert "eval.user@example.test" not in assistant.content
    assert "2345 6789 0123" not in assistant.content
    assert "[REDACTED_EMAIL_ADDRESS]" in assistant.content
    assert "[REDACTED_AADHAAR_NUMBER]" in assistant.content
    assert stored_approval.status == "approved"


def _make_run_manager():
    from modules.runs.manager import RunManager

    return RunManager()
