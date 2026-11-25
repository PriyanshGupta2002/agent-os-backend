import asyncio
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
