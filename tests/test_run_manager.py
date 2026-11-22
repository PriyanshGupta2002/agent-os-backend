import pytest

from modules.runs.manager import Run, RunManager, RunStatus
import asyncio


def test_create_run():

    manager = RunManager()

    run = manager.create_run("thread-123")

    assert run.thread_id == "thread-123"
    assert run.status == RunStatus.PENDING
    assert manager.get_run(run.run_id) == run
    assert manager.get_active_run("thread-123") == run


def test_prevent_multiple_active_runs():

    manager = RunManager()

    manager.create_run("thread-123")

    with pytest.raises(ValueError):
        manager.create_run("thread-123")


def test_different_threads_can_have_active_runs():

    manager = RunManager()

    run_one = manager.create_run("thread-1")
    run_two = manager.create_run("thread-2")

    assert run_one.run_id != run_two.run_id


def test_run_lifecycle():

    manager = RunManager()
    run = manager.create_run("thread-123")

    started = manager.start_run(run.run_id)

    assert started.status == RunStatus.RUNNING
    assert started.started_at is not None

    completed = manager.complete_run(run.run_id)

    assert completed.status == RunStatus.COMPLETED
    assert completed.finished_at is not None
    assert manager.get_active_run("thread-123") is None


def test_failed_run_releases_thread():

    manager = RunManager()
    run = manager.create_run("thread-123")

    manager.start_run(run.run_id)
    failed = manager.fail_run(run.run_id, "Agent execution failed")

    assert failed.status == RunStatus.FAILED
    assert failed.error == "Agent execution failed"
    assert manager.get_active_run("thread-123") is None

    new_run = manager.create_run("thread-123")
    assert new_run.status == RunStatus.PENDING


@pytest.mark.asyncio
async def test_execute_run_completes():

    manager = RunManager()
    run = manager.create_run("thread-123")

    async def execution():
        await asyncio.sleep(0.1)

    task = manager.execute_run(run.run_id, execution)

    assert run.status == RunStatus.RUNNING

    await task

    assert run.status == RunStatus.COMPLETED
    assert run.finished_at is not None
    assert manager.get_active_run("thread-123") is None


@pytest.mark.asyncio
async def test_execute_run_fails():

    manager = RunManager()
    run = manager.create_run("thread-123")

    async def execution():
        raise RuntimeError("Agent execution failed")

    task = manager.execute_run(run.run_id, execution)

    await task

    assert run.status == RunStatus.FAILED
    assert run.error == "Agent execution failed"
    assert manager.get_active_run("thread-123") is None


@pytest.mark.asyncio
async def test_execute_run_cancellation():

    manager = RunManager()
    run = manager.create_run("thread-123")

    async def execution():
        await asyncio.sleep(10)

    task = manager.execute_run(run.run_id, execution)

    await asyncio.sleep(0.1)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert run.status == RunStatus.CANCELLED
    assert manager.get_active_run("thread-123") is None


@pytest.mark.asyncio
async def test_cancel_run():
    manager = RunManager()
    run = manager.create_run("thread-1")

    async def long_running_execution():
        await asyncio.sleep(10)

    task = manager.execute_run(
        run.run_id,
        long_running_execution,
    )
    await asyncio.sleep(0)

    manager.cancel_run(run.run_id)

    with pytest.raises(asyncio.CancelledError):
        await task

    assert run.status == RunStatus.CANCELLED
