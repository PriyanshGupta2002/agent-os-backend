import asyncio
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from modules.agent_protocol.services import AgentProtocolService
from modules.runs.manager import RunManager, RunStatus


class FakeAsyncSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False


@pytest.fixture
def mock_message_persistence(monkeypatch):
    save_mock = AsyncMock()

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

    assert saved_message["conversation_id"] == UUID(thread_id)
    assert saved_message["role"] == "user"
    assert saved_message["content"] == content


@pytest.mark.asyncio
async def test_execute_publishes_protocol_events(
    monkeypatch,
    mock_message_persistence,
):
    async def fake_stream_chat(agent, message, thread_id):
        yield {
            "type": "activity",
            "agent": "researcher",
            "status": "started",
        }
        yield {
            "type": "token",
            "content": "Hello ",
        }
        yield {
            "type": "token",
            "content": "AgentOS",
        }
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    broker = FakeEventBroker()

    service = AgentProtocolService(
        agent=object(),
        run_manager=object(),
        event_broker=broker,
    )

    run_id = uuid4()
    thread_id = str(uuid4())

    await service._execute(
        run_id=run_id,
        thread_id=thread_id,
        message="Say hello",
    )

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

    assert len(events) == 8

    assert events[0].params.data["event"] == "message-start"
    assert events[1].params.data["event"] == "content-block-start"
    assert events[2].method == "lifecycle"
    assert events[3].params.data["delta"]["text"] == "Hello "
    assert events[4].params.data["delta"]["text"] == "AgentOS"
    assert events[5].params.data["event"] == "content-block-finish"
    assert events[6].params.data["event"] == "message-finish"
    assert events[7].method == "lifecycle"
    assert events[7].params.data["event"] == "completed"

    # Every event must belong to the same run.
    assert len(broker.published_run_ids) == 8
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
        yield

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
    assert last_event.params.data["error"] == "Agent execution failed"

    assert all(
        published_run_id == str(run_id) for published_run_id in broker.published_run_ids
    )


@pytest.mark.asyncio
async def test_cancel_run_publishes_interrupted_event(
    monkeypatch,
    mock_message_persistence,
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

    thread_id = str(uuid4())

    run_id = service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Research AI",
                }
            ]
        },
    )

    run = manager.get_run(run_id)

    # Wait until agent execution starts.
    await started.wait()

    # Cancel the run.
    manager.cancel_run(run_id)

    with pytest.raises(asyncio.CancelledError):
        await run.task

    # Verify run status.
    assert run.status == RunStatus.CANCELLED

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
    assert manager.get_active_run(thread_id) is None
    assert run.finished_at is not None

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
        yield {
            "type": "token",
            "content": "Hello AgentOS",
        }
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    # First call saves the user message.
    # Second call fails while saving the assistant message.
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
        )

    # Both persistence attempts must have happened.
    assert mock_message_persistence.await_count == 2

    saved_calls = mock_message_persistence.await_args_list

    assert saved_calls[0].kwargs["role"] == "user"
    assert saved_calls[0].kwargs["content"] == "Say hello"

    assert saved_calls[1].kwargs["role"] == "assistant"
    assert saved_calls[1].kwargs["content"] == "Hello AgentOS"

    # Run must fail, not complete.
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
    run_manager = RunManager()

    service = AgentProtocolService(
        agent=None,
        run_manager=run_manager,
        event_broker=broker,
    )

    run_id = uuid4()
    thread_id = str(uuid4())

    with pytest.raises(RuntimeError, match="User message persistence failed"):
        await service._execute(
            run_id=run_id,
            thread_id=thread_id,
            message="Hello AgentOS",
        )

    assert mock_message_persistence.await_count == 1

    last_event = broker.events[-1]

    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "failed"
    assert last_event.params.data["error"] == "User message persistence failed"


@pytest.mark.asyncio
async def test_cancel_run_during_user_message_persistence(
    mock_message_persistence,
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

    thread_id = str(uuid4())

    run_id = service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Research AI",
                }
            ]
        },
    )

    run = manager.get_run(run_id)

    await persistence_started.wait()

    manager.cancel_run(run_id)

    with pytest.raises(asyncio.CancelledError):
        await run.task

    assert run.status == RunStatus.CANCELLED

    last_event = broker.events[-1]

    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "interrupted"

    assert broker.published_run_ids[-1] == str(run_id)


@pytest.mark.asyncio
async def test_agent_protocol_run_completes_successfully(
    monkeypatch,
    mock_message_persistence,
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

    thread_id = str(uuid4())

    run_id = service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello AgentOS",
                }
            ]
        },
    )

    run = manager.get_run(run_id)

    await run.task

    assert run.status == RunStatus.COMPLETED
    assert run.finished_at is not None
    assert run.error is None

    assert manager.get_active_run(thread_id) is None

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
):
    manager = RunManager()
    broker = FakeEventBroker()

    async def failing_stream_chat(agent, message, thread_id):
        raise RuntimeError("Agent execution failed")
        yield  # Makes this an async generator

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        failing_stream_chat,
    )

    service = AgentProtocolService(
        agent=object(),
        run_manager=manager,
        event_broker=broker,
    )

    thread_id = str(uuid4())

    run_id = service.start_run(
        thread_id=thread_id,
        input_data={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello AgentOS",
                }
            ]
        },
    )

    run = manager.get_run(run_id)

    await run.task

    assert run.status == RunStatus.FAILED
    assert run.error == "Agent execution failed"
    assert run.finished_at is not None

    assert manager.get_active_run(thread_id) is None

    last_event = broker.events[-1]

    assert last_event.method == "lifecycle"
    assert last_event.params.data["event"] == "failed"
    assert last_event.params.data["error"] == "Agent execution failed"
