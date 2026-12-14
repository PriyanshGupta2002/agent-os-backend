import asyncio
from uuid import UUID, uuid4
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from db.session import AsyncSessionLocal
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.runs.manager import RunManager, RunStatus


@pytest_asyncio.fixture
async def conversation_id():
    """Create a real conversation because Run.thread_id has a foreign key."""
    user_id = None
    conversation_uuid = None

    async with AsyncSessionLocal() as db:
        user = User(
            email=f"agent-protocol-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()

        conversation = Conversation(
            user_id=user.id,
            title="Agent Protocol Test",
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)

        user_id = user.id
        conversation_uuid = conversation.id

    yield conversation_uuid

    # Remove test data. Conversation deletion cascades to its runs.
    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        if user is not None:
            await db.delete(user)
            await db.commit()


@pytest_asyncio.fixture
async def second_conversation_id():
    """Create a second conversation for cross-thread ownership tests."""
    user_id = None
    conversation_uuid = None

    async with AsyncSessionLocal() as db:
        user = User(
            email=f"agent-protocol-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()

        conversation = Conversation(
            user_id=user.id,
            title="Second Agent Protocol Test",
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)

        user_id = user.id
        conversation_uuid = conversation.id

    yield conversation_uuid

    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        if user is not None:
            await db.delete(user)
            await db.commit()


@pytest.fixture
def mock_message_persistence(monkeypatch):
    save_mock = AsyncMock()
    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        Mock(return_value=object()),
    )

    class FakeAsyncSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(
        "modules.agent_protocol.services.AsyncSessionLocal",
        FakeAsyncSession,
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.save_message",
        save_mock,
    )

    return save_mock


class FakeEventBroker:
    def __init__(self):
        self.events = []
        self.published_run_ids = []

    async def publish(self, thread_id, event, run_id):
        self.events.append(event)
        self.published_run_ids.append(run_id)
        return event


def assert_user_message_saved(save_mock, thread_id, content):
    save_mock.assert_awaited_once()

    saved_message = save_mock.call_args.kwargs
    assert saved_message["conversation_id"] == UUID(str(thread_id))
    assert saved_message["role"] == "user"
    assert saved_message["content"] == content


@pytest.mark.asyncio
async def test_execute_publishes_protocol_events(
    monkeypatch,
    mock_message_persistence,
):
    build_tools = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        build_tools,
    )

    async def fake_stream_chat(agent, message, thread_id):
        yield {
            "type": "activity",
            "agent": "researcher",
            "status": "started",
        }
        yield {
            "type": "agent_activity",
            "activity_type": "tool_start",
            "tool_call_id": "tool-run-1",
            "tool_name": "search_repositories",
            "provider": "github",
            "status": "running",
        }
        yield {"type": "token", "content": "Hello "}
        yield {"type": "token", "content": "AgentOS"}
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    broker = FakeEventBroker()
    redis_client = object()
    service = AgentProtocolService(
        agent=object(),
        run_manager=object(),
        event_broker=broker,
        redis=redis_client,
    )

    run_id = uuid4()
    thread_id = str(uuid4())
    user_id = uuid4()

    await service._execute(
        run_id=run_id,
        thread_id=thread_id,
        message="Say hello",
        user_id=user_id,
    )

    build_tools.assert_awaited_once()
    assert build_tools.await_args.kwargs["user_id"] == user_id
    assert build_tools.await_args.kwargs["redis"] is redis_client

    # Verify user and assistant message persistence.
    assert mock_message_persistence.await_count == 2

    saved_calls = mock_message_persistence.await_args_list
    user_message = saved_calls[0].kwargs
    assistant_message = saved_calls[1].kwargs

    assert user_message["conversation_id"] == UUID(thread_id)
    assert user_message["role"] == "user"
    assert user_message["content"] == "Say hello"

    assert assistant_message["conversation_id"] == UUID(thread_id)
    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"] == "Hello AgentOS"

    # Verify protocol events.
    events = broker.events
    assert len(events) == 10
    assert events[0].params.data["event"] == "message-start"
    assert events[1].params.data["event"] == "content-block-start"
    assert events[2].method == "lifecycle"
    assert events[3].method == "activity"
    assert events[3].params.data["type"] == "tool_start"
    assert events[3].params.data["run_id"] == str(run_id)
    assert events[4].params.data["delta"]["text"] == "Hello "
    assert events[5].params.data["delta"]["text"] == "AgentOS"
    assert events[6].method == "activity"
    assert events[6].params.data["type"] == "activity_end"
    assert events[7].params.data["event"] == "content-block-finish"
    assert events[8].params.data["event"] == "message-finish"
    assert events[9].method == "lifecycle"
    assert events[9].params.data["event"] == "completed"

    # Every event must belong to the same run.
    assert len(broker.published_run_ids) == 10
    assert all(
        published_run_id == str(run_id) for published_run_id in broker.published_run_ids
    )


@pytest.mark.asyncio
async def test_execute_publishes_failure_event(
    monkeypatch,
    mock_message_persistence,
):
    async def failing_stream_chat(agent, message, thread_id):
        raise RuntimeError("Agent execution failed")
        yield  # Makes this an async generator.

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        failing_stream_chat,
    )

    broker = FakeEventBroker()
    service = AgentProtocolService(
        agent=object(),
        run_manager=object(),
        event_broker=broker,
    )

    run_id = uuid4()
    thread_id = str(uuid4())

    with pytest.raises(RuntimeError, match="Agent execution failed"):
        await service._execute(
            run_id=run_id,
            thread_id=thread_id,
            message="Test",
            user_id=uuid4(),
        )

    # Only the user message should be saved.
    assert_user_message_saved(
        mock_message_persistence,
        thread_id,
        "Test",
    )

    last_event = broker.events[-1]
    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "failed"
    assert last_event.params.data["error"] == "The run failed. Please try again."
    activity_end = next(
        event
        for event in broker.events
        if event.method == "activity"
        and event.params.data["type"] == "activity_end"
    )
    assert activity_end.params.data["status"] == "failed"

    assert all(
        published_run_id == str(run_id) for published_run_id in broker.published_run_ids
    )


@pytest.mark.asyncio
async def test_cancel_run_publishes_interrupted_event(
    monkeypatch,
    mock_message_persistence,
    conversation_id,
):
    manager = RunManager()
    broker = FakeEventBroker()
    started = asyncio.Event()

    async def fake_stream_chat(agent, message, thread_id):
        yield {
            "type": "activity",
            "agent": "researcher",
            "status": "started",
        }
        started.set()
        await asyncio.sleep(10)

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    service = AgentProtocolService(
        agent=object(),
        run_manager=manager,
        event_broker=broker,
    )

    thread_id = str(conversation_id)

    run_id = await service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Research AI",
                }
            ]
        },
        user_id=uuid4(),
    )

    # Wait until agent execution starts before cancelling.
    await asyncio.wait_for(started.wait(), timeout=5)

    task = manager._tasks[run_id]
    await manager.cancel_run(run_id)

    with pytest.raises(asyncio.CancelledError):
        await task

    run = await manager.get_run(run_id)
    assert run is not None
    assert run.status == RunStatus.CANCELLED.value
    assert run.finished_at is not None

    # Only the user message should be saved.
    assert_user_message_saved(
        mock_message_persistence,
        thread_id,
        "Research AI",
    )

    # Verify interrupted lifecycle event.
    last_event = broker.events[-1]
    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "interrupted"
    assert await manager.get_active_run(conversation_id) is None

    # Verify all events belong to the correct run.
    assert all(
        published_run_id == str(run_id) for published_run_id in broker.published_run_ids
    )


@pytest.mark.asyncio
async def test_execute_fails_when_assistant_message_persistence_fails(
    monkeypatch,
    mock_message_persistence,
):
    async def fake_stream_chat(agent, message, thread_id):
        yield {"type": "token", "content": "Hello AgentOS"}
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    # First call saves the user message. Second call fails for the assistant.
    mock_message_persistence.side_effect = [
        None,
        RuntimeError("Assistant message persistence failed"),
    ]

    broker = FakeEventBroker()
    service = AgentProtocolService(
        agent=object(),
        run_manager=object(),
        event_broker=broker,
    )

    run_id = uuid4()
    thread_id = str(uuid4())

    with pytest.raises(
        RuntimeError,
        match="Assistant message persistence failed",
    ):
        await service._execute(
            run_id=run_id,
            thread_id=thread_id,
            message="Say hello",
            user_id=uuid4(),
        )

    assert mock_message_persistence.await_count == 2

    saved_calls = mock_message_persistence.await_args_list
    assert saved_calls[0].kwargs["role"] == "user"
    assert saved_calls[0].kwargs["content"] == "Say hello"
    assert saved_calls[1].kwargs["role"] == "assistant"
    assert saved_calls[1].kwargs["content"] == "Hello AgentOS"

    lifecycle_events = [
        event.params.data["event"]
        for event in broker.events
        if event.method == "lifecycle"
    ]
    assert "failed" in lifecycle_events
    assert "completed" not in lifecycle_events
    assert lifecycle_events[-1] == "failed"


@pytest.mark.asyncio
async def test_execute_publishes_failure_when_user_message_persistence_fails(
    mock_message_persistence,
):
    mock_message_persistence.side_effect = RuntimeError(
        "User message persistence failed"
    )

    broker = FakeEventBroker()
    service = AgentProtocolService(
        agent=None,
        run_manager=RunManager(),
        event_broker=broker,
    )

    run_id = uuid4()
    thread_id = str(uuid4())

    with pytest.raises(RuntimeError, match="User message persistence failed"):
        await service._execute(
            run_id=run_id,
            thread_id=thread_id,
            message="Hello AgentOS",
            user_id=uuid4(),
        )

    assert mock_message_persistence.await_count == 1

    last_event = broker.events[-1]
    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "failed"
    assert last_event.params.data["error"] == "The run failed. Please try again."


@pytest.mark.asyncio
async def test_cancel_run_during_user_message_persistence(
    mock_message_persistence,
    conversation_id,
):
    manager = RunManager()
    broker = FakeEventBroker()
    persistence_started = asyncio.Event()

    async def slow_save_message(**kwargs):
        persistence_started.set()
        await asyncio.sleep(10)

    mock_message_persistence.side_effect = slow_save_message

    service = AgentProtocolService(
        agent=object(),
        run_manager=manager,
        event_broker=broker,
    )

    thread_id = str(conversation_id)

    run_id = await service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Research AI",
                }
            ]
        },
        user_id=uuid4(),
    )

    await asyncio.wait_for(persistence_started.wait(), timeout=5)

    task = manager._tasks[run_id]
    await manager.cancel_run(run_id)

    with pytest.raises(asyncio.CancelledError):
        await task

    run = await manager.get_run(run_id)
    assert run is not None
    assert run.status == RunStatus.CANCELLED.value

    last_event = broker.events[-1]
    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "interrupted"
    assert broker.published_run_ids[-1] == str(run_id)


@pytest.mark.asyncio
async def test_agent_protocol_run_completes_successfully(
    monkeypatch,
    mock_message_persistence,
    conversation_id,
):
    manager = RunManager()
    broker = FakeEventBroker()

    async def fake_stream_chat(agent, message, thread_id):
        yield {"type": "token", "content": "Hello "}
        yield {"type": "token", "content": "AgentOS"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    service = AgentProtocolService(
        agent=object(),
        run_manager=manager,
        event_broker=broker,
    )

    thread_id = str(conversation_id)

    run_id = await service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello AgentOS",
                }
            ]
        },
        user_id=uuid4(),
    )

    task = manager._tasks[run_id]
    await task

    run = await manager.get_run(run_id)
    assert run is not None
    assert run.status == RunStatus.COMPLETED.value
    assert run.finished_at is not None
    assert run.error is None

    assert await manager.get_active_run(conversation_id) is None

    last_event = broker.events[-1]
    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "completed"

    assert all(
        published_run_id == str(run_id) for published_run_id in broker.published_run_ids
    )


@pytest.mark.asyncio
async def test_agent_protocol_run_fails_on_agent_exception(
    monkeypatch,
    mock_message_persistence,
    conversation_id,
):
    manager = RunManager()
    broker = FakeEventBroker()

    async def failing_stream_chat(agent, message, thread_id):
        raise RuntimeError("Agent execution failed")
        yield  # Makes this an async generator.

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        failing_stream_chat,
    )

    service = AgentProtocolService(
        agent=object(),
        run_manager=manager,
        event_broker=broker,
    )

    thread_id = str(conversation_id)

    run_id = await service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello AgentOS",
                }
            ]
        },
        user_id=uuid4(),
    )

    task = manager._tasks[run_id]
    await task

    run = await manager.get_run(run_id)
    assert run is not None
    assert run.status == RunStatus.FAILED.value
    assert run.error == "Agent execution failed"
    assert run.finished_at is not None

    assert await manager.get_active_run(conversation_id) is None

    last_event = broker.events[-1]
    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "failed"
    assert last_event.params.data["error"] == "The run failed. Please try again."


@pytest.mark.asyncio
async def test_cancel_run_successfully(conversation_id):
    manager = RunManager()
    run = await manager.create_run(conversation_id)

    async def execution():
        await asyncio.sleep(10)

    task = await manager.execute_run(run.id, execution)

    # Allow the execution task to start.
    await asyncio.sleep(0)

    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=FakeEventBroker(),
    )

    await service.cancel_run(
        thread_id=str(conversation_id),
        run_id=run.id,
    )

    with pytest.raises(asyncio.CancelledError):
        await task

    updated_run = await manager.get_run(run.id)
    assert updated_run is not None
    assert updated_run.status == RunStatus.CANCELLED.value
    assert updated_run.finished_at is not None
    assert await manager.get_active_run(conversation_id) is None


@pytest.mark.asyncio
async def test_cancel_nonexistent_run(conversation_id):
    manager = RunManager()
    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=FakeEventBroker(),
    )

    with pytest.raises(ValueError, match="Run not found"):
        await service.cancel_run(
            thread_id=str(conversation_id),
            run_id=uuid4(),
        )


@pytest.mark.asyncio
async def test_cancel_run_from_different_thread(
    conversation_id,
    second_conversation_id,
):
    manager = RunManager()
    run = await manager.create_run(conversation_id)

    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=FakeEventBroker(),
    )

    with pytest.raises(ValueError, match="Run not found"):
        await service.cancel_run(
            thread_id=str(second_conversation_id),
            run_id=run.id,
        )


@pytest.mark.asyncio
async def test_agent_protocol_recovers_after_failed_run(
    monkeypatch,
    mock_message_persistence,
    conversation_id,
):
    manager = RunManager()
    broker = FakeEventBroker()
    call_count = 0

    async def fake_stream_chat(agent, message, thread_id):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            raise RuntimeError("Agent execution failed")
            yield

        yield {"type": "token", "content": "Recovery "}
        yield {"type": "token", "content": "successful"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    service = AgentProtocolService(
        agent=object(),
        run_manager=manager,
        event_broker=broker,
    )

    thread_id = str(conversation_id)

    # First run intentionally fails.
    first_run_id = await service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "First attempt",
                }
            ]
        },
        user_id=uuid4(),
    )

    first_task = manager._tasks[first_run_id]
    await first_task

    first_run = await manager.get_run(first_run_id)
    assert first_run is not None
    assert first_run.status == RunStatus.FAILED.value
    assert await manager.get_active_run(conversation_id) is None

    # Second run on the same thread should succeed.
    second_run_id = await service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Retry after failure",
                }
            ]
        },
        user_id=uuid4(),
    )

    second_task = manager._tasks[second_run_id]
    await second_task

    second_run = await manager.get_run(second_run_id)
    assert second_run is not None
    assert second_run_id != first_run_id
    assert second_run.status == RunStatus.COMPLETED.value
    assert second_run.finished_at is not None
    assert await manager.get_active_run(conversation_id) is None

    # Verify lifecycle events for both runs.
    lifecycle_events = [
        (published_run_id, event.params.data["event"])
        for event, published_run_id in zip(
            broker.events,
            broker.published_run_ids,
        )
        if event.method == "lifecycle"
    ]

    assert (str(first_run_id), "failed") in lifecycle_events
    assert (str(second_run_id), "completed") in lifecycle_events
