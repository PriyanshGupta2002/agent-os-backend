import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest
import pytest_asyncio

from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.runs.manager import RunManager, RunStatus

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def conversation_id(test_session_factory):
    async with test_session_factory() as db:
        user = User(
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()

        conversation = Conversation(
            user_id=user.id,
            title="Test Conversation",
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)

        return conversation.id


@pytest_asyncio.fixture
async def second_conversation_id(test_session_factory):
    async with test_session_factory() as db:
        user = User(
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()

        conversation = Conversation(
            user_id=user.id,
            title="Second Test Conversation",
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)

        return conversation.id


# ---------------------------------------------------------------------------
# Run creation and retrieval
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_run_persists_to_database(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    assert run.id is not None
    assert run.thread_id == conversation_id
    assert run.status == RunStatus.PENDING.value
    assert run.created_at is not None

    fetched_run = await manager.get_run(run.id)

    assert fetched_run is not None
    assert fetched_run.id == run.id
    assert fetched_run.thread_id == conversation_id


@pytest.mark.asyncio
async def test_get_run_and_active_run(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    fetched = await manager.get_run(run.id)
    active = await manager.get_active_run(conversation_id)

    assert fetched is not None
    assert fetched.id == run.id
    assert active is not None
    assert active.id == run.id

    await manager.start_run(run.id)
    await manager.complete_run(run.id)

    active = await manager.get_active_run(conversation_id)

    assert active is None


# ---------------------------------------------------------------------------
# Active run constraints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prevent_duplicate_active_run(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    await manager.create_run(conversation_id)

    with pytest.raises(ValueError, match="already has an active run"):
        await manager.create_run(conversation_id)


@pytest.mark.asyncio
async def test_different_threads_can_have_active_runs(
    mock_run_manager_db,
    conversation_id,
    second_conversation_id,
):
    manager = RunManager()

    run_one = await manager.create_run(conversation_id)
    run_two = await manager.create_run(second_conversation_id)

    assert run_one.id != run_two.id
    assert run_one.thread_id != run_two.thread_id

    assert await manager.get_active_run(conversation_id) is not None
    assert await manager.get_active_run(second_conversation_id) is not None


# ---------------------------------------------------------------------------
# Run lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_lifecycle_completed(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    started = await manager.start_run(run.id)

    assert started.status == RunStatus.RUNNING.value
    assert started.started_at is not None

    completed = await manager.complete_run(run.id)

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.finished_at is not None

    assert await manager.get_active_run(conversation_id) is None


@pytest.mark.asyncio
async def test_failed_run_releases_thread(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    first_run = await manager.create_run(conversation_id)

    await manager.start_run(first_run.id)

    failed = await manager.fail_run(
        first_run.id,
        "Agent execution failed",
    )

    assert failed.status == RunStatus.FAILED.value
    assert failed.error == "Agent execution failed"
    assert failed.finished_at is not None

    assert await manager.get_active_run(conversation_id) is None

    second_run = await manager.create_run(conversation_id)

    assert second_run.status == RunStatus.PENDING.value
    assert second_run.thread_id == conversation_id


@pytest.mark.asyncio
async def test_run_lifecycle_cancelled(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    await manager.start_run(run.id)

    cancelled = await manager.mark_cancelled(run.id)

    assert cancelled.status == RunStatus.CANCELLED.value
    assert cancelled.finished_at is not None

    assert await manager.get_active_run(conversation_id) is None


# ---------------------------------------------------------------------------
# Background execution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_run_completes_and_cleans_task(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    async def execution():
        await asyncio.sleep(0.01)

    task = await manager.execute_run(run.id, execution)

    await task

    completed = await manager.get_run(run.id)

    assert completed.status == RunStatus.COMPLETED.value
    assert completed.finished_at is not None
    assert run.id not in manager._tasks
    assert await manager.get_active_run(conversation_id) is None


@pytest.mark.asyncio
async def test_execute_run_failure_updates_status(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    async def execution():
        raise RuntimeError("Agent execution failed")

    task = await manager.execute_run(run.id, execution)

    await task

    failed = await manager.get_run(run.id)

    assert failed.status == RunStatus.FAILED.value
    assert failed.error == "Agent execution failed"
    assert failed.finished_at is not None
    assert run.id not in manager._tasks
    assert await manager.get_active_run(conversation_id) is None


@pytest.mark.asyncio
async def test_cancel_run_cancels_background_task(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()

    run = await manager.create_run(conversation_id)

    started = asyncio.Event()

    async def execution():
        started.set()
        await asyncio.Event().wait()

    task = await manager.execute_run(run.id, execution)

    await started.wait()

    await manager.cancel_run(run.id)

    with pytest.raises(asyncio.CancelledError):
        await task

    cancelled = await manager.get_run(run.id)

    assert cancelled.status == RunStatus.CANCELLED.value
    assert cancelled.finished_at is not None
    assert run.id not in manager._tasks
    assert await manager.get_active_run(conversation_id) is None


# ---------------------------------------------------------------------------
# Durable execution ownership and recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_claim_pending_persists_execution_ownership_and_stale_recovery(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager(owner_id="worker-1", lease_seconds=30)
    run = await manager.create_run(conversation_id)
    payload = {
        "run_id": str(run.id),
        "thread_id": str(conversation_id),
        "message": "Hello",
        "user_id": str(uuid4()),
        "request_id": "req-1",
    }

    claimed = await manager.claim_pending_run_for_execution(
        run.id,
        execution_payload=payload,
    )

    assert claimed is not None
    assert claimed.status == RunStatus.RUNNING.value
    assert claimed.execution_owner == "worker-1"
    assert claimed.execution_attempt == 1
    assert claimed.execution_payload == payload
    assert claimed.execution_lease_expires_at is not None

    assert (
        await manager.claim_stale_runs(
            now=claimed.execution_lease_expires_at - timedelta(seconds=1)
        )
        == []
    )

    recovery_manager = RunManager(owner_id="worker-2", lease_seconds=30)
    recovered = await recovery_manager.claim_stale_runs(
        now=claimed.execution_lease_expires_at + timedelta(seconds=1)
    )

    assert len(recovered) == 1
    assert recovered[0].execution_owner == "worker-2"
    assert recovered[0].execution_attempt == 2
    assert recovered[0].execution_payload == payload

    stale_completion = await manager.complete_run(
        run.id,
        owner_id="worker-1",
        attempt=1,
    )
    assert stale_completion.status == RunStatus.RUNNING.value

    completed = await recovery_manager.complete_run(
        run.id,
        owner_id="worker-2",
        attempt=2,
    )
    assert completed.status == RunStatus.COMPLETED.value
    assert completed.execution_owner is None
    assert completed.execution_payload is None


@pytest.mark.asyncio
async def test_renew_execution_lease_rejects_stale_owner(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager(owner_id="worker-1", lease_seconds=30)
    run = await manager.create_run(conversation_id)
    claimed = await manager.claim_pending_run_for_execution(run.id)

    assert await manager.renew_execution_lease(
        run.id,
        owner_id="worker-1",
        attempt=claimed.execution_attempt,
    )
    assert not await manager.renew_execution_lease(
        run.id,
        owner_id="worker-2",
        attempt=claimed.execution_attempt,
    )


@pytest.mark.asyncio
async def test_graceful_shutdown_releases_lease_without_cancelling_run(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager(
        owner_id="worker-1",
        lease_seconds=30,
        heartbeat_interval_seconds=60,
    )
    run = await manager.create_run(conversation_id)
    payload = {
        "run_id": str(run.id),
        "thread_id": str(conversation_id),
        "message": "Hello",
        "user_id": str(uuid4()),
        "request_id": "req-shutdown",
    }
    claimed = await manager.claim_pending_run_for_execution(
        run.id,
        execution_payload=payload,
    )
    started = asyncio.Event()

    async def execution():
        started.set()
        await asyncio.Event().wait()

    task = await manager.schedule_started_run(
        run.id,
        execution,
        owner_id=claimed.execution_owner,
        attempt=claimed.execution_attempt,
    )
    await started.wait()

    await manager.stop(timeout=0.01)

    with pytest.raises(asyncio.CancelledError):
        await task

    stored = await manager.get_run(run.id)
    assert stored.status == RunStatus.RUNNING.value
    assert stored.execution_owner is None
    assert stored.execution_payload == payload

    recovered = await RunManager(owner_id="worker-2").claim_stale_runs(
        now=stored.execution_lease_expires_at + timedelta(seconds=1)
    )
    assert len(recovered) == 1
    assert recovered[0].execution_owner == "worker-2"


@pytest.mark.asyncio
async def test_cancel_pending_run_marks_cancelled(
    mock_run_manager_db,
    conversation_id,
):
    manager = RunManager()
    run = await manager.create_run(conversation_id)

    cancelled = await manager.cancel_run(run.id)

    assert cancelled.status == RunStatus.CANCELLED.value
    assert await manager.get_active_run(conversation_id) is None


@pytest.mark.asyncio
async def test_second_recovery_worker_cannot_reclaim_leased_stale_run(
    mock_run_manager_db,
    conversation_id,
):
    from datetime import datetime, timezone

    from sqlalchemy import update

    from modules.runs import manager as run_manager_module
    from modules.runs.models import Run

    manager = RunManager(owner_id="dead-worker", lease_seconds=30)
    run = await manager.create_run(conversation_id)
    await manager.claim_pending_run_for_execution(run.id)
    stale_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    async with run_manager_module.AsyncSessionLocal() as db:
        await db.execute(
            update(Run)
            .where(Run.id == run.id)
            .values(execution_lease_expires_at=stale_at)
        )
        await db.commit()

    now = datetime.now(timezone.utc)
    first = await RunManager(owner_id="worker-1").claim_stale_runs(now=now)
    second = await RunManager(owner_id="worker-2").claim_stale_runs(now=now)

    assert len(first) == 1
    assert first[0].id == run.id
    assert second == []
