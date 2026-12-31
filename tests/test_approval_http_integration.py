from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.security import create_access_token
from db.session import get_db
from modules.agent_protocol.router import router as agent_protocol_router
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.models import User
from modules.chat.models import Message
from modules.conversations.models import Conversation
from modules.idempotency.models import IdempotencyKey
from modules.outbox.events import RUN_RESUME_EVENT
from modules.outbox.handlers import handle_run_resume
from modules.outbox.models import OutboxEvent
from modules.outbox.store import OutboxEventSnapshot
from modules.runs.manager import RunManager, RunPaused, RunStatus
from modules.runs.models import Run, ToolApproval


class FakeBroker:
    def __init__(self):
        self.events = []

    async def publish(self, thread_id, event, run_id):
        self.events.append(event)
        return event


def make_write_tool(tool_name="create_issue"):
    tool = Mock()
    tool.name = f"github_{tool_name}_abc123"
    tool.metadata = {
        "provider": "github",
        "mcp_tool_name": tool_name,
        "tool_policy": "write",
        "integration_id": str(uuid4()),
        "integration_name": "Synthetic GitHub",
    }
    return tool


def make_interrupt(tool, *, interrupt_id="interrupt-1", tool_call_id="call-1"):
    return SimpleNamespace(
        id=interrupt_id,
        value={
            "type": "tool_approval",
            "tool_call_id": tool_call_id,
            "name": tool.name,
            "args": {"repo": "synthetic-demo", "title": "Synthetic approval"},
            "description": "Create an issue",
        },
    )


class StatefulFakeAgent:
    def __init__(self, interrupts_by_call):
        self.interrupts_by_call = interrupts_by_call
        self.calls = 0

    async def aget_state(self, config):
        interrupts = self.interrupts_by_call[
            min(self.calls, len(self.interrupts_by_call) - 1)
        ]
        self.calls += 1
        return SimpleNamespace(
            tasks=[SimpleNamespace(interrupts=interrupts)] if interrupts else []
        )


@pytest_asyncio.fixture
async def approval_db(test_engine):
    """Real separate connections against the isolated test database."""
    return async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


@pytest.fixture
def approval_app(monkeypatch, approval_db):
    for target in (
        "modules.runs.manager.AsyncSessionLocal",
        "modules.agent_protocol.services.AsyncSessionLocal",
        "modules.idempotency.store.AsyncSessionLocal",
        "modules.outbox.handlers.AsyncSessionLocal",
        "modules.usage.services.AsyncSessionLocal",
    ):
        monkeypatch.setattr(target, approval_db)

    app = FastAPI()
    app.include_router(agent_protocol_router, prefix="/api/v1")

    async def override_get_db():
        async with approval_db() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    return app


@pytest_asyncio.fixture
async def approval_actors(approval_db):
    async with approval_db() as db:
        owner = User(
            email=f"approval-owner-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        stranger = User(
            email=f"approval-stranger-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add_all([owner, stranger])
        await db.flush()
        conversation = Conversation(
            user_id=owner.id,
            title="Approval HTTP Integration",
        )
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
    async with approval_db() as db:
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


async def prepare_paused_run(
    monkeypatch,
    actors,
    *,
    outbox_enabled=True,
    tool=None,
):
    tool = tool or make_write_tool()
    interrupt = make_interrupt(tool)
    agent = StatefulFakeAgent([[interrupt], [interrupt], []])
    stream_calls = []

    async def fake_stream_chat(
        agent,
        message,
        thread_id,
        resume=None,
        callbacks=None,
    ):
        stream_calls.append(resume)
        if resume is None:
            yield {"type": "token", "content": "Checking synthetic integration. "}
        else:
            yield {"type": "token", "content": "Approved and completed. "}
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        Mock(return_value=agent),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        AsyncMock(return_value=[tool]),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    manager = RunManager()
    run = await manager.create_run(actors.conversation_id)
    await manager.start_run(run.id)
    broker = FakeBroker()
    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=broker,
        checkpointer=object(),
        outbox_enabled=outbox_enabled,
    )
    with pytest.raises(RunPaused):
        await service._execute(
            run_id=run.id,
            thread_id=str(actors.conversation_id),
            message="Create a synthetic issue",
            user_id=actors.owner_id,
        )

    return SimpleNamespace(
        service=service,
        manager=manager,
        broker=broker,
        run=run,
        tool=tool,
        interrupt=interrupt,
        stream_calls=stream_calls,
        agent=agent,
    )


def auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


async def get_approval(approval_db, run_id):
    async with approval_db() as db:
        result = await db.execute(
            select(ToolApproval).where(ToolApproval.run_id == run_id)
        )
        return result.scalar_one()


async def get_run(approval_db, run_id):
    async with approval_db() as db:
        return await db.get(Run, run_id)


@pytest.mark.asyncio
async def test_http_approval_authorized_completes_run_and_emits_outbox(
    approval_app,
    approval_actors,
    approval_db,
    monkeypatch,
):
    prepared = await prepare_paused_run(
        monkeypatch,
        approval_actors,
        outbox_enabled=True,
    )
    approval = await get_approval(approval_db, prepared.run.id)
    approval_app.state.agent_protocol_service = prepared.service
    approval_app.state.run_manager = prepared.manager

    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            f"/api/v1/agent-protocol/threads/{approval_actors.conversation_id}"
            f"/runs/{prepared.run.id}/approvals/{approval.id}",
            headers=auth_headers(approval_actors.owner_token),
            json={"decision": "approve"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "approved"

    task = prepared.manager._tasks.get(prepared.run.id)
    assert task is not None
    await task

    stored_run = await get_run(approval_db, prepared.run.id)
    stored_approval = await get_approval(approval_db, prepared.run.id)
    assert stored_run.status == RunStatus.COMPLETED.value
    assert stored_approval.status == "approved"
    assert stored_approval.resolved_at is not None
    assert prepared.stream_calls[-1] == {
        prepared.interrupt.id: {"type": "approve"}
    }

    async with approval_db() as db:
        assistant_messages = (
            await db.execute(
                select(Message).where(
                    Message.conversation_id == approval_actors.conversation_id,
                    Message.role == "assistant",
                )
            )
        ).scalars().all()
        events = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.aggregate_id == prepared.run.id
                )
            )
        ).scalars().all()
    assert any("Approved and completed" in m.content for m in assistant_messages)
    assert any(
        event.event_type == "agent.protocol_event"
        and event.payload["event"]["params"]["data"].get("type")
        == "approval_resolved"
        and event.payload["event"]["params"]["data"].get("approval_id")
        == str(approval.id)
        for event in events
    )


@pytest.mark.asyncio
async def test_http_approval_unauthorized_user_cannot_resolve(
    approval_app,
    approval_actors,
    approval_db,
    monkeypatch,
):
    prepared = await prepare_paused_run(monkeypatch, approval_actors)
    approval = await get_approval(approval_db, prepared.run.id)
    approval_app.state.agent_protocol_service = prepared.service
    approval_app.state.run_manager = prepared.manager

    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            f"/api/v1/agent-protocol/threads/{approval_actors.conversation_id}"
            f"/runs/{prepared.run.id}/approvals/{approval.id}",
            headers=auth_headers(approval_actors.stranger_token),
            json={"decision": "approve"},
        )

    assert response.status_code == 404
    stored_approval = await get_approval(approval_db, prepared.run.id)
    stored_run = await get_run(approval_db, prepared.run.id)
    assert stored_approval.status == "pending"
    assert stored_run.status == RunStatus.WAITING_APPROVAL.value


@pytest.mark.asyncio
async def test_http_approval_idempotency_claim_replays_and_outbox_resumes(
    approval_app,
    approval_actors,
    approval_db,
    monkeypatch,
):
    prepared = await prepare_paused_run(
        monkeypatch,
        approval_actors,
        outbox_enabled=True,
    )
    approval = await get_approval(approval_db, prepared.run.id)
    approval_app.state.agent_protocol_service = prepared.service
    approval_app.state.run_manager = prepared.manager
    idempotency_key = f"approval-http-{uuid4()}"
    url = (
        f"/api/v1/agent-protocol/threads/{approval_actors.conversation_id}"
        f"/runs/{prepared.run.id}/approvals/{approval.id}"
    )

    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        first = await client.post(
            url,
            headers={
                **auth_headers(approval_actors.owner_token),
                "Idempotency-Key": idempotency_key,
            },
            json={"decision": "approve"},
        )
        duplicate = await client.post(
            url,
            headers={
                **auth_headers(approval_actors.owner_token),
                "Idempotency-Key": idempotency_key,
            },
            json={"decision": "approve"},
        )

    assert first.status_code == 200
    assert duplicate.status_code == 200
    assert duplicate.json() == first.json()

    async with approval_db() as db:
        claim = (
            await db.execute(
                select(IdempotencyKey).where(
                    IdempotencyKey.scope
                    == "agent_protocol.approval.resolve",
                    IdempotencyKey.resource_id == approval.id,
                )
            )
        ).scalar_one()
        events = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.aggregate_id == prepared.run.id
                )
            )
        ).scalars().all()
    assert claim.status == "completed"
    assert claim.response_status_code == 200
    assert claim.response_body["status"] == "approved"
    approval_resolved_events = [
        event for event in events
        if event.event_type == "agent.protocol_event"
        and event.payload["event"]["params"]["data"].get("type")
        == "approval_resolved"
    ]
    resume_events = [
        event for event in events if event.event_type == RUN_RESUME_EVENT
    ]
    assert len(approval_resolved_events) == 1
    assert len(resume_events) == 1
    assert resume_events[0].payload["resume"][prepared.interrupt.id] == {
        "type": "approve"
    }

    resume_row = resume_events[0]
    snapshot = OutboxEventSnapshot(
        id=resume_row.id,
        dedupe_key=resume_row.dedupe_key,
        event_type=resume_row.event_type,
        aggregate_type=resume_row.aggregate_type,
        aggregate_id=resume_row.aggregate_id,
        payload=resume_row.payload,
        attempts=resume_row.attempts or 1,
        lock_token=uuid4(),
    )
    await handle_run_resume(
        snapshot,
        service=prepared.service,
        run_manager=prepared.manager,
    )
    task = prepared.manager._tasks.get(prepared.run.id)
    assert task is not None
    await task
    stored_run = await get_run(approval_db, prepared.run.id)
    assert stored_run.status == RunStatus.COMPLETED.value

    # Repeating the same approval with the same key replays without new events.
    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        replay_after_completion = await client.post(
            url,
            headers={
                **auth_headers(approval_actors.owner_token),
                "Idempotency-Key": idempotency_key,
            },
            json={"decision": "approve"},
        )
    assert replay_after_completion.status_code == 200
    async with approval_db() as db:
        resume_count = await db.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(
                OutboxEvent.aggregate_id == prepared.run.id,
                OutboxEvent.event_type == RUN_RESUME_EVENT,
            )
        )
    assert resume_count == 1


@pytest.mark.asyncio
async def test_http_approval_after_completion_repeats_without_resume(
    approval_app,
    approval_actors,
    approval_db,
    monkeypatch,
):
    prepared = await prepare_paused_run(
        monkeypatch,
        approval_actors,
        outbox_enabled=True,
    )
    approval = await get_approval(approval_db, prepared.run.id)
    approval_app.state.agent_protocol_service = prepared.service
    approval_app.state.run_manager = prepared.manager
    url = (
        f"/api/v1/agent-protocol/threads/{approval_actors.conversation_id}"
        f"/runs/{prepared.run.id}/approvals/{approval.id}"
    )

    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        first = await client.post(
            url,
            headers=auth_headers(approval_actors.owner_token),
            json={"decision": "approve"},
        )
        task = prepared.manager._tasks.get(prepared.run.id)
        assert task is not None
        await task
        repeated = await client.post(
            url,
            headers=auth_headers(approval_actors.owner_token),
            json={"decision": "approve"},
        )

    assert first.status_code == 200
    assert repeated.status_code == 200
    assert repeated.json()["status"] == "approved"
    assert prepared.manager._tasks.get(prepared.run.id) is None
    async with approval_db() as db:
        resume_count = await db.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(
                OutboxEvent.aggregate_id == prepared.run.id,
                OutboxEvent.event_type == RUN_RESUME_EVENT,
            )
        )
    assert resume_count == 0


@pytest.mark.asyncio
async def test_http_approval_after_rejection_conflicts(
    approval_app,
    approval_actors,
    approval_db,
    monkeypatch,
):
    prepared = await prepare_paused_run(
        monkeypatch,
        approval_actors,
        outbox_enabled=True,
    )
    approval = await get_approval(approval_db, prepared.run.id)
    approval_app.state.agent_protocol_service = prepared.service
    approval_app.state.run_manager = prepared.manager
    url = (
        f"/api/v1/agent-protocol/threads/{approval_actors.conversation_id}"
        f"/runs/{prepared.run.id}/approvals/{approval.id}"
    )

    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        rejected = await client.post(
            url,
            headers=auth_headers(approval_actors.owner_token),
            json={"decision": "reject"},
        )
        task = prepared.manager._tasks.get(prepared.run.id)
        assert task is not None
        await task
        late_approve = await client.post(
            url,
            headers=auth_headers(approval_actors.owner_token),
            json={"decision": "approve"},
        )

    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert late_approve.status_code == 409
    assert late_approve.json()["detail"] == "Approval is no longer pending"
    stored_approval = await get_approval(approval_db, prepared.run.id)
    assert stored_approval.status == "rejected"
    stored_run = await get_run(approval_db, prepared.run.id)
    assert stored_run.status == RunStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_http_approval_stale_interrupt_rolls_back_claim_and_approval(
    approval_app,
    approval_actors,
    approval_db,
    monkeypatch,
):
    prepared = await prepare_paused_run(
        monkeypatch,
        approval_actors,
        outbox_enabled=True,
    )
    approval = await get_approval(approval_db, prepared.run.id)
    approval_app.state.agent_protocol_service = prepared.service
    approval_app.state.run_manager = prepared.manager

    async with approval_db() as db:
        row = await db.get(ToolApproval, approval.id)
        row.interrupt_id = "stale-interrupt-id"
        await db.commit()

    idempotency_key = f"approval-stale-{uuid4()}"
    url = (
        f"/api/v1/agent-protocol/threads/{approval_actors.conversation_id}"
        f"/runs/{prepared.run.id}/approvals/{approval.id}"
    )
    async with AsyncClient(
        transport=ASGITransport(app=approval_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            url,
            headers={
                **auth_headers(approval_actors.owner_token),
                "Idempotency-Key": idempotency_key,
            },
            json={"decision": "approve"},
        )

    assert response.status_code == 409
    assert "stale or no longer matches" in response.json()["detail"]
    async with approval_db() as db:
        stored_approval = await db.get(ToolApproval, approval.id)
        claim_count = await db.scalar(
            select(func.count())
            .select_from(IdempotencyKey)
            .where(
                IdempotencyKey.scope == "agent_protocol.approval.resolve",
                IdempotencyKey.resource_id == approval.id,
            )
        )
        resume_count = await db.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(
                OutboxEvent.aggregate_id == prepared.run.id,
                OutboxEvent.event_type == RUN_RESUME_EVENT,
            )
        )
    assert stored_approval.status == "pending"
    assert stored_approval.resolved_at is None
    assert claim_count == 0
    assert resume_count == 0
    stored_run = await get_run(approval_db, prepared.run.id)
    assert stored_run.status == RunStatus.WAITING_APPROVAL.value
