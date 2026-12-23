import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy import func, select

from modules.agent_protocol.router import router as agent_protocol_router
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.idempotency.models import IdempotencyKey
from modules.integrations.models import IntegrationConnection
from modules.integrations.service import create_user_integration
from modules.outbox.events import (
    INTEGRATION_TOOL_CACHE_REFRESH_EVENT,
    RUN_CANCEL_EVENT,
    RUN_EXECUTE_EVENT,
    RUN_RESUME_EVENT,
)
from modules.outbox.handlers import (
    handle_run_cancel,
    handle_run_execute,
    handle_run_resume,
)
from modules.outbox.models import OutboxEvent
from modules.outbox.store import OutboxEventSnapshot
from modules.runs.manager import RunManager, RunStatus
from modules.runs.models import Run


class FakeBroker:
    async def publish(self, *args, **kwargs):
        return None


@pytest_asyncio.fixture
async def outbox_db(monkeypatch, test_session_factory):
    for target in (
        "modules.runs.manager.AsyncSessionLocal",
        "modules.outbox.handlers.AsyncSessionLocal",
        "modules.agent_protocol.services.AsyncSessionLocal",
    ):
        monkeypatch.setattr(target, test_session_factory)
    return test_session_factory


@pytest_asyncio.fixture
async def user_id(test_session_factory):
    async with test_session_factory() as db:
        user = User(
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        return user.id


async def _create_thread(test_session_factory, user_id):
    async with test_session_factory() as db:
        conversation = Conversation(user_id=user_id, title="Test")
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)
        return conversation.id


@pytest.mark.asyncio
async def test_keyed_start_run_atomically_creates_run_and_outbox_event(
    outbox_db,
    test_session_factory,
    user_id,
    monkeypatch,
):
    thread_id = await _create_thread(test_session_factory, user_id)

    async def fake_get_conversation(db, uid, conversation_id):
        return SimpleNamespace(id=conversation_id, user_id=uid)

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        fake_get_conversation,
    )

    app = FastAPI()
    app.include_router(agent_protocol_router, prefix="/api/v1")
    manager = RunManager()
    app.state.run_manager = manager
    app.state.agent_protocol_service = AgentProtocolService(
        None,
        manager,
        FakeBroker(),
        outbox_enabled=True,
    )

    async def override_get_db():
        async with test_session_factory() as db:
            yield db

    async def override_user():
        return SimpleNamespace(id=user_id)

    from db.session import get_db

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_user

    payload = {
        "id": 1,
        "method": "run.start",
        "params": {
            "assistantId": "agentos-supervisor",
            "input": {
                "messages": [{"role": "user", "content": "Hello"}]
            },
        },
    }

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        first = await client.post(
            f"/api/v1/agent-protocol/threads/{thread_id}/runs",
            headers={"Idempotency-Key": "start-key-1"},
            json=payload,
        )
        second = await client.post(
            f"/api/v1/agent-protocol/threads/{thread_id}/runs",
            headers={"Idempotency-Key": "start-key-1"},
            json=payload,
        )

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json() == second.json()

    async with test_session_factory() as db:
        run_count = await db.scalar(select(func.count()).select_from(Run))
        outbox_count = await db.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(OutboxEvent.event_type == RUN_EXECUTE_EVENT)
        )
        idem = (
            await db.execute(
                select(IdempotencyKey).where(
                    IdempotencyKey.scope == "agent_protocol.run.start"
                )
            )
        ).scalar_one()
    assert run_count == 1
    assert outbox_count == 1
    assert idem.response_status_code == 202


@pytest.mark.asyncio
async def test_shared_session_cancel_persists_flag_and_command(
    outbox_db,
    test_session_factory,
    user_id,
):
    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(thread_id=thread_id, status=RunStatus.RUNNING.value)
        db.add(run)
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    service = AgentProtocolService(
        None,
        RunManager(),
        FakeBroker(),
        outbox_enabled=True,
    )
    async with test_session_factory() as db:
        await service.cancel_run(
            str(thread_id),
            run_id,
            db=db,
            commit=False,
        )
        await db.commit()

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
        event = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.event_type == RUN_CANCEL_EVENT
                )
            )
        ).scalar_one()
    assert stored.cancel_requested_at is not None
    assert stored.status == RunStatus.RUNNING.value
    assert event.payload["run_id"] == str(run_id)
    assert event.payload["thread_id"] == str(thread_id)


@pytest.mark.asyncio
async def test_run_execute_handler_claims_pending_and_schedules_once(
    outbox_db,
    test_session_factory,
    user_id,
):
    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(thread_id=thread_id, status=RunStatus.PENDING.value)
        db.add(run)
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    calls = []

    class FakeService:
        async def _execute(self, **kwargs):
            calls.append(kwargs)

    manager = RunManager()
    event = OutboxEventSnapshot(
        id=uuid4(),
        dedupe_key="run.execute-test",
        event_type=RUN_EXECUTE_EVENT,
        aggregate_type="run",
        aggregate_id=run_id,
        payload={
            "run_id": str(run_id),
            "thread_id": str(thread_id),
            "message": "Hello",
            "user_id": str(user_id),
            "request_id": "req-1",
        },
        attempts=1,
        lock_token=uuid4(),
    )
    await handle_run_execute(event, service=FakeService(), run_manager=manager)
    task = manager._tasks.get(run_id)
    assert task is not None
    await asyncio.wait_for(task, 2)
    await handle_run_execute(event, service=FakeService(), run_manager=manager)

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
    assert stored.status == RunStatus.COMPLETED.value
    assert len(calls) == 1
    assert calls[0]["message"] == "Hello"


@pytest.mark.asyncio
async def test_run_cancel_handler_marks_remote_running_run_cancelled(
    outbox_db,
    test_session_factory,
    user_id,
):
    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(thread_id=thread_id, status=RunStatus.RUNNING.value)
        db.add(run)
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    event = OutboxEventSnapshot(
        id=uuid4(),
        dedupe_key="run.cancel-test",
        event_type=RUN_CANCEL_EVENT,
        aggregate_type="run",
        aggregate_id=run_id,
        payload={"run_id": str(run_id), "thread_id": str(thread_id)},
        attempts=1,
        lock_token=uuid4(),
    )
    await handle_run_cancel(event, run_manager=RunManager())

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
        protocol_events = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.dedupe_key.like(f"run.cancel:{run_id}:%")
                )
            )
        ).scalars().all()
    assert stored.status == RunStatus.CANCELLED.value
    assert stored.cancel_requested_at is not None
    assert {event.dedupe_key for event in protocol_events} == {
        f"run.cancel:{run_id}:activity_end",
        f"run.cancel:{run_id}:lifecycle",
    }


@pytest.mark.asyncio
async def test_create_integration_shared_session_enqueues_cache_event(
    outbox_db,
    test_session_factory,
    user_id,
    monkeypatch,
):
    async def fake_discover_tools(*args, **kwargs):
        return []

    monkeypatch.setattr(
        "modules.integrations.service.discover_tools",
        fake_discover_tools,
    )

    async with test_session_factory() as db:
        integration = await create_user_integration(
            db=db,
            user_id=user_id,
            data={
                "provider": "custom",
                "name": "Custom",
                "server_url": "https://example.com/mcp",
                "auth_type": "none",
            },
            redis=None,
            commit=False,
        )
        await db.commit()

    async with test_session_factory() as db:
        stored = await db.get(IntegrationConnection, integration.id)
        event = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.event_type
                    == INTEGRATION_TOOL_CACHE_REFRESH_EVENT
                )
            )
        ).scalar_one()
    assert stored is not None
    assert stored.created_at is not None
    assert event.aggregate_id == integration.id


@pytest.mark.asyncio
async def test_run_resume_handler_claims_waiting_and_schedules_once(
    outbox_db,
    test_session_factory,
    user_id,
):
    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(
            thread_id=thread_id,
            status=RunStatus.WAITING_APPROVAL.value,
        )
        db.add(run)
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    calls = []

    class FakeService:
        async def _execute(self, **kwargs):
            calls.append(kwargs)

    manager = RunManager()
    event = OutboxEventSnapshot(
        id=uuid4(),
        dedupe_key="run.resume-test",
        event_type=RUN_RESUME_EVENT,
        aggregate_type="run",
        aggregate_id=run_id,
        payload={
            "run_id": str(run_id),
            "thread_id": str(thread_id),
            "message": "",
            "user_id": str(user_id),
            "request_id": "req-resume",
            "resume": {"interrupt-1": {"type": "approve"}},
        },
        attempts=1,
        lock_token=uuid4(),
    )
    await handle_run_resume(event, service=FakeService(), run_manager=manager)
    task = manager._tasks.get(run_id)
    assert task is not None
    await asyncio.wait_for(task, 2)
    await handle_run_resume(event, service=FakeService(), run_manager=manager)

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
    assert stored.status == RunStatus.COMPLETED.value
    assert len(calls) == 1
    assert calls[0]["resume"] == {"interrupt-1": {"type": "approve"}}


@pytest.mark.asyncio
async def test_run_cancel_handler_cancels_pending_run_and_enqueues_interrupted(
    outbox_db,
    test_session_factory,
    user_id,
):
    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(thread_id=thread_id, status=RunStatus.PENDING.value)
        db.add(run)
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    event = OutboxEventSnapshot(
        id=uuid4(),
        dedupe_key="run.cancel-pending",
        event_type=RUN_CANCEL_EVENT,
        aggregate_type="run",
        aggregate_id=run_id,
        payload={"run_id": str(run_id), "thread_id": str(thread_id)},
        attempts=1,
        lock_token=uuid4(),
    )
    await handle_run_cancel(event, run_manager=RunManager())

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
        protocol_events = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.dedupe_key.like(f"run.cancel:{run_id}:%")
                )
            )
        ).scalars().all()
    assert stored.status == RunStatus.CANCELLED.value
    assert stored.finished_at is not None
    assert {event.dedupe_key for event in protocol_events} == {
        f"run.cancel:{run_id}:activity_end",
        f"run.cancel:{run_id}:lifecycle",
    }


@pytest.mark.asyncio
async def test_run_cancel_handler_cancels_waiting_approval(
    outbox_db,
    test_session_factory,
    user_id,
):
    from modules.runs.models import ToolApproval

    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(
            thread_id=thread_id,
            status=RunStatus.WAITING_APPROVAL.value,
        )
        db.add(run)
        await db.flush()
        approval = ToolApproval(
            run_id=run.id,
            conversation_id=thread_id,
            user_id=user_id,
            interrupt_id="interrupt-1",
            tool_call_id="call-1",
            provider="github",
            integration_name="My GitHub",
            tool_alias="github_create_issue",
            tool_name="create_issue",
            arguments={"title": "Bug"},
            summary="Create a GitHub issue",
            status="pending",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=15),
        )
        db.add(approval)
        await db.commit()
        await db.refresh(run)
        await db.refresh(approval)
        run_id = run.id
        approval_id = approval.id

    service = AgentProtocolService(
        None,
        RunManager(),
        FakeBroker(),
        outbox_enabled=True,
    )
    event = OutboxEventSnapshot(
        id=uuid4(),
        dedupe_key="run.cancel-waiting",
        event_type=RUN_CANCEL_EVENT,
        aggregate_type="run",
        aggregate_id=run_id,
        payload={"run_id": str(run_id), "thread_id": str(thread_id)},
        attempts=1,
        lock_token=uuid4(),
    )
    await handle_run_cancel(
        event,
        run_manager=RunManager(),
        service=service,
    )

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
        stored_approval = await db.get(ToolApproval, approval_id)
        events = (
            await db.execute(
                select(OutboxEvent).where(
                    OutboxEvent.aggregate_id == run_id
                )
            )
        ).scalars().all()
    assert stored.status == RunStatus.CANCELLED.value
    assert stored_approval.status == "cancelled"
    assert stored_approval.resolved_at is not None
    assert any(
        event.dedupe_key
        == f"approval:{approval_id}:approval_cancelled"
        for event in events
    )
    assert {
        event.dedupe_key
        for event in events
        if event.dedupe_key.startswith(f"run.cancel:{run_id}:")
    } == {
        f"run.cancel:{run_id}:activity_end",
        f"run.cancel:{run_id}:lifecycle",
    }


@pytest.mark.asyncio
async def test_stale_running_run_is_recovered_with_persisted_payload(
    outbox_db,
    test_session_factory,
    user_id,
):
    from modules.runs.recovery import RunRecoveryWorker

    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(
            thread_id=thread_id,
            status=RunStatus.RUNNING.value,
            execution_owner="dead-worker",
            execution_attempt=1,
            execution_lease_expires_at=(
                datetime.now(timezone.utc) - timedelta(seconds=1)
            ),
        )
        db.add(run)
        await db.flush()
        payload = {
            "run_id": str(run.id),
            "thread_id": str(thread_id),
            "message": "Recovered",
            "user_id": str(user_id),
            "request_id": "req-recover",
        }
        run.execution_payload = payload
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    calls = []

    class FakeService:
        async def _execute(self, **kwargs):
            calls.append(kwargs)

    manager = RunManager(owner_id="recovery-worker", lease_seconds=30)
    worker = RunRecoveryWorker(manager, FakeService(), batch_size=10)

    assert await worker.recover_once() == 1
    task = manager._tasks.get(run_id)
    assert task is not None
    await asyncio.wait_for(task, 2)

    async with test_session_factory() as db:
        stored = await db.get(Run, run_id)
    assert len(calls) == 1
    assert calls[0]["run_id"] == run_id
    assert calls[0]["message"] == "Recovered"
    assert calls[0]["request_id"] == "req-recover"
    assert stored.status == RunStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_waiting_approval_resume_payload_is_recovered_after_crash(
    outbox_db,
    test_session_factory,
    user_id,
):
    from sqlalchemy import update

    from modules.runs import manager as run_manager_module
    from modules.runs.recovery import RunRecoveryWorker
    from modules.runs.models import Run

    thread_id = await _create_thread(test_session_factory, user_id)
    async with test_session_factory() as db:
        run = Run(
            thread_id=thread_id,
            status=RunStatus.WAITING_APPROVAL.value,
        )
        db.add(run)
        await db.commit()
        await db.refresh(run)
        run_id = run.id

    payload = {
        "run_id": str(run_id),
        "thread_id": str(thread_id),
        "message": "",
        "user_id": str(user_id),
        "request_id": "req-resume-recovery",
        "resume": {"interrupt-1": {"type": "approve"}},
    }
    crashed_manager = RunManager(owner_id="dead-worker", lease_seconds=30)
    claimed = await crashed_manager.claim_waiting_run_for_resume(
        run_id,
        execution_payload=payload,
    )
    assert claimed is not None

    async with run_manager_module.AsyncSessionLocal() as db:
        await db.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(
                execution_lease_expires_at=(
                    datetime.now(timezone.utc) - timedelta(seconds=1)
                )
            )
        )
        await db.commit()

    calls = []

    class FakeService:
        async def _execute(self, **kwargs):
            calls.append(kwargs)

    manager = RunManager(owner_id="recovery-worker", lease_seconds=30)
    worker = RunRecoveryWorker(manager, FakeService(), batch_size=10)

    assert await worker.recover_once() == 1
    task = manager._tasks.get(run_id)
    assert task is not None
    await asyncio.wait_for(task, 2)

    assert len(calls) == 1
    assert calls[0]["resume"] == {"interrupt-1": {"type": "approve"}}
    assert calls[0]["request_id"] == "req-resume-recovery"
