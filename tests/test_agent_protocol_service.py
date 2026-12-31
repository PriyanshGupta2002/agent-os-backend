import asyncio
from types import SimpleNamespace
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
    class FakeAgent:
        async def aget_state(self, config):
            return SimpleNamespace(tasks=[])

    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        Mock(return_value=FakeAgent()),
    )

    class FakeAsyncSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def get(self, model, key):
            return None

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


class FakeRunManager:
    async def get_run(self, run_id):
        return SimpleNamespace(partial_response=None)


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

    async def fake_stream_chat(agent, message, thread_id, resume=None):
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
        run_manager=FakeRunManager(),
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
    assert events[6].params.data["event"] == "content-block-finish"
    assert events[7].params.data["event"] == "message-finish"
    assert events[8].method == "activity"
    assert events[8].params.data["type"] == "activity_end"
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
    async def failing_stream_chat(agent, message, thread_id, resume=None):
        raise RuntimeError("Agent execution failed")
        yield  # Makes this an async generator.

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        failing_stream_chat,
    )

    broker = FakeEventBroker()
    service = AgentProtocolService(
        agent=object(),
        run_manager=FakeRunManager(),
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

    async def fake_stream_chat(agent, message, thread_id, resume=None):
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
    async def fake_stream_chat(agent, message, thread_id, resume=None):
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
        run_manager=FakeRunManager(),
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

    async def fake_stream_chat(agent, message, thread_id, resume=None):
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

    async def failing_stream_chat(agent, message, thread_id, resume=None):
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

    async def fake_stream_chat(agent, message, thread_id, resume=None):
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


# ---------------------------------------------------------------------------
# Human-in-the-loop tool approvals
# ---------------------------------------------------------------------------

from datetime import datetime, timedelta, timezone  # noqa: E402

from modules.runs.manager import RunPaused  # noqa: E402
from modules.runs.models import ToolApproval  # noqa: E402


@pytest_asyncio.fixture
async def approval_context():
    async with AsyncSessionLocal() as db:
        user = User(
            email=f"approval-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()

        conversation = Conversation(
            user_id=user.id,
            title="Approval Conversation",
        )
        db.add(conversation)
        await db.commit()
        await db.refresh(user)
        await db.refresh(conversation)

        user_id = user.id
        conversation_id = conversation.id

    yield user_id, conversation_id

    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        if user is not None:
            await db.delete(user)
            await db.commit()


def make_write_tool(tool_name="create_issue"):
    tool = Mock()
    tool.name = f"github_{tool_name}_abc123"
    tool.metadata = {
        "provider": "github",
        "mcp_tool_name": tool_name,
        "tool_policy": "write",
        "integration_id": str(uuid4()),
        "integration_name": "My GitHub",
    }
    return tool


def make_interrupt(tool, *, interrupt_id="interrupt-1", tool_call_id="call-1"):
    return SimpleNamespace(
        id=interrupt_id,
        value={
            "type": "tool_approval",
            "tool_call_id": tool_call_id,
            "name": tool.name,
            "args": {"owner": "acme", "repo": "app", "title": "Bug"},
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


async def prepare_paused_run(
    monkeypatch,
    approval_context,
    *,
    tool=None,
    interrupt_id="interrupt-1",
):
    user_id, conversation_id = approval_context
    tool = tool or make_write_tool()
    interrupt = make_interrupt(tool, interrupt_id=interrupt_id)
    agent = StatefulFakeAgent([[interrupt], [interrupt], []])
    stream_calls = []

    async def fake_stream_chat(agent, message, thread_id, resume=None):
        stream_calls.append(resume)
        yield {"type": "token", "content": "Checking GitHub access. "}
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
    run = await manager.create_run(conversation_id)
    await manager.start_run(run.id)
    broker = FakeEventBroker()
    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=broker,
        checkpointer=object(),
    )

    with pytest.raises(RunPaused):
        await service._execute(
            run_id=run.id,
            thread_id=str(conversation_id),
            message="Create an issue",
            user_id=user_id,
        )

    return service, manager, broker, run, tool, interrupt, stream_calls, user_id, conversation_id


@pytest.mark.asyncio
async def test_execute_pauses_and_persists_write_approval(
    monkeypatch,
    approval_context,
):
    (
        service,
        manager,
        broker,
        run,
        tool,
        interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    refreshed = await manager.get_run(run.id)
    assert refreshed is not None
    assert refreshed.status == RunStatus.WAITING_APPROVAL.value
    assert refreshed.partial_response == "Checking GitHub access. "

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    assert len(approvals) == 1
    approval = approvals[0]
    assert approval.provider == "github"
    assert approval.tool_name == "create_issue"
    assert approval.summary == "Create a GitHub issue"
    assert approval.status == "pending"
    assert approval.allowed_decisions == ["approve", "reject", "respond"]
    assert approval.integration_name == "My GitHub"

    approval_events = [
        event
        for event in broker.events
        if event.method == "activity"
        and event.params.data.get("type") == "approval_required"
    ]
    assert len(approval_events) == 1
    data = approval_events[0].params.data
    assert data["approval_id"] == str(approval.approval_id)
    assert data["allowed_decisions"] == ["approve", "reject", "respond"]
    assert data["arguments"]["title"] == "Bug"
    assert any(
        event.method == "lifecycle"
        and event.params.data.get("event") == "waiting_approval"
        for event in broker.events
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "message", "expected_status", "expected_event"),
    [
        ("approve", None, "approved", "approval_resolved"),
        ("reject", None, "rejected", "approval_rejected"),
        ("respond", "I created it manually", "answered", "approval_answered"),
    ],
)
async def test_resolve_approval_resumes_run(
    monkeypatch,
    approval_context,
    decision,
    message,
    expected_status,
    expected_event,
):
    (
        service,
        manager,
        broker,
        run,
        tool,
        interrupt,
        stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    approval_id = approvals[0].approval_id

    resolved = await service.resolve_approval(
        thread_id=conversation_id,
        run_id=run.id,
        approval_id=approval_id,
        user_id=user_id,
        decision=decision,
        message=message,
    )
    assert resolved.status == expected_status

    task = manager._tasks[run.id]
    await task

    refreshed = await manager.get_run(run.id)
    assert refreshed is not None
    assert refreshed.status == RunStatus.COMPLETED.value
    assert refreshed.partial_response is None

    assert stream_calls[-1] == {
        interrupt.id: (
            {"type": "respond", "message": message}
            if decision == "respond"
            else {"type": decision}
        )
    }
    assert any(
        event.method == "activity"
        and event.params.data.get("type") == expected_event
        for event in broker.events
    )


@pytest.mark.asyncio
async def test_resolve_approval_rejects_unknown_decision_for_tool(
    monkeypatch,
    approval_context,
):
    tool = make_write_tool("create_branch")
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        _interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context, tool=tool)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    assert approvals[0].allowed_decisions == ["approve", "reject"]

    with pytest.raises(ValueError, match="not allowed for this tool"):
        await service.resolve_approval(
            thread_id=conversation_id,
            run_id=run.id,
            approval_id=approvals[0].approval_id,
            user_id=user_id,
            decision="respond",
            message="Nope",
        )


@pytest.mark.asyncio
async def test_resolve_approval_requires_answer_for_respond(
    monkeypatch,
    approval_context,
):
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        _interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )

    with pytest.raises(ValueError, match="An answer is required"):
        await service.resolve_approval(
            thread_id=conversation_id,
            run_id=run.id,
            approval_id=approvals[0].approval_id,
            user_id=user_id,
            decision="respond",
            message="   ",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "expected_status"),
    [("approve", "approved"), ("reject", "rejected")],
)
async def test_resolve_approval_transactional_session_after_rollback(
    monkeypatch,
    approval_context,
    decision,
    expected_status,
):
    # Regression (MissingGreenlet): the transactional/idempotent-HTTP path
    # passes the request session into resolve_approval, which rolls it back
    # before building the agent. Rollback expires ORM state, so reading
    # approval.interrupt_id afterwards used to trigger an implicit lazy load
    # and raise sqlalchemy.exc.MissingGreenlet (HTTP 500).
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    approval_id = approvals[0].approval_id

    async with AsyncSessionLocal() as db:
        resolved = await service.resolve_approval(
            thread_id=conversation_id,
            run_id=run.id,
            approval_id=approval_id,
            user_id=user_id,
            decision=decision,
            db=db,
            commit=False,
        )
        assert resolved.status == expected_status
        assert resolved.approval_id == approval_id
        assert resolved.arguments["title"] == "Bug"
        await db.rollback()

    # Rolled back: the row is untouched and still pending.
    async with AsyncSessionLocal() as db:
        row = await db.get(ToolApproval, approval_id)
        assert row is not None
        assert row.status == "pending"
        assert row.interrupt_id == interrupt.id


@pytest.mark.asyncio
async def test_resolve_approval_transactional_duplicate_and_conflict(
    monkeypatch,
    approval_context,
):
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        _interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    approval_id = approvals[0].approval_id

    from sqlalchemy import delete

    from modules.outbox.models import OutboxEvent

    try:
        async with AsyncSessionLocal() as db:
            resolved = await service.resolve_approval(
                thread_id=conversation_id,
                run_id=run.id,
                approval_id=approval_id,
                user_id=user_id,
                decision="approve",
                db=db,
                commit=True,
            )
            assert resolved.status == "approved"

        # Duplicate idempotent request: same decision returns the
        # already-resolved approval instead of erroring or re-resuming.
        async with AsyncSessionLocal() as db:
            again = await service.resolve_approval(
                thread_id=conversation_id,
                run_id=run.id,
                approval_id=approval_id,
                user_id=user_id,
                decision="approve",
                db=db,
                commit=False,
            )
            assert again.status == "approved"
            await db.rollback()

        # Conflicting decision on a resolved approval is rejected and the
        # stored decision is unchanged (rollback path).
        async with AsyncSessionLocal() as db:
            with pytest.raises(ValueError, match="no longer pending"):
                await service.resolve_approval(
                    thread_id=conversation_id,
                    run_id=run.id,
                    approval_id=approval_id,
                    user_id=user_id,
                    decision="reject",
                    db=db,
                    commit=False,
                )
            await db.rollback()

        async with AsyncSessionLocal() as db:
            row = await db.get(ToolApproval, approval_id)
            assert row is not None
            assert row.status == "approved"
    finally:
        async with AsyncSessionLocal() as db:
            await db.execute(
                delete(OutboxEvent).where(
                    OutboxEvent.dedupe_key.in_(
                        [
                            f"approval:{approval_id}:approval_resolved",
                            f"run.resume:{run.id}:{approval_id}",
                        ]
                    )
                )
            )
            await db.commit()


@pytest.mark.asyncio
async def test_resolve_approval_preserves_idempotency_claim_in_caller_transaction(
    monkeypatch,
    approval_context,
):
    # Regression: resolve_approval used to end its validation read with a
    # full db.rollback(). In the idempotent HTTP path the caller owns the
    # transaction (the idempotency claim row was inserted in it, uncommitted,
    # via a released savepoint), so the rollback discarded the claim.
    # complete_idempotent_request then updated zero rows and the HTTP layer
    # raised RuntimeError("Idempotency request could not be completed
    # atomically") -> HTTP 500, rolling back the approval resolution too.
    # Uses a real AsyncSessionLocal session: the savepoint-joined test
    # factory would mask a full rollback.
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        _interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    approval_id = approvals[0].approval_id

    from sqlalchemy import delete

    from modules.idempotency.models import IdempotencyKey
    from modules.idempotency.service import (
        begin_idempotent_request,
        complete_idempotent_request,
    )
    from modules.outbox.models import OutboxEvent

    scope = "agent_protocol.approval.resolve"
    key = f"approval-resolve-{uuid4()}"
    request_payload = {
        "thread_id": str(conversation_id),
        "run_id": str(run.id),
        "approval_id": str(approval_id),
        "body": {"decision": "approve", "message": None},
    }
    handle = None
    try:
        async with AsyncSessionLocal() as db:
            handle = await begin_idempotent_request(
                user_id=user_id,
                scope=scope,
                key=key,
                request_payload=request_payload,
                db=db,
            )
            assert handle.active is True
            assert handle.record_id is not None

            resolved = await service.resolve_approval(
                thread_id=conversation_id,
                run_id=run.id,
                approval_id=approval_id,
                user_id=user_id,
                decision="approve",
                db=db,
                commit=False,
            )
            assert resolved.status == "approved"

            # The claim row must still exist in this transaction.
            completed = await complete_idempotent_request(
                handle,
                status_code=200,
                response_body={"status": resolved.status},
                resource_id=approval_id,
                db=db,
            )
            assert completed is True
            await db.commit()

        async with AsyncSessionLocal() as db:
            row = await db.get(ToolApproval, approval_id)
            assert row is not None
            assert row.status == "approved"

            # A duplicate request with the same key/payload replays.
            replay = await begin_idempotent_request(
                user_id=user_id,
                scope=scope,
                key=key,
                request_payload=request_payload,
                db=db,
            )
            assert replay.active is False
            assert replay.replay is not None
            assert replay.replay.response_body == {"status": "approved"}
            await db.rollback()
    finally:
        async with AsyncSessionLocal() as db:
            if handle is not None and handle.record_id is not None:
                await db.execute(
                    delete(IdempotencyKey).where(
                        IdempotencyKey.id == handle.record_id
                    )
                )
            await db.execute(
                delete(OutboxEvent).where(
                    OutboxEvent.dedupe_key.in_(
                        [
                            f"approval:{approval_id}:approval_resolved",
                            f"run.resume:{run.id}:{approval_id}",
                        ]
                    )
                )
            )
            await db.commit()


@pytest.mark.asyncio
async def test_resolve_approval_transactional_expired_approval(
    monkeypatch,
    approval_context,
):
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        _interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    approval_id = approvals[0].approval_id

    async with AsyncSessionLocal() as db:
        row = await db.get(ToolApproval, approval_id)
        assert row is not None
        row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        await db.commit()

    async with AsyncSessionLocal() as db:
        resolved = await service.resolve_approval(
            thread_id=conversation_id,
            run_id=run.id,
            approval_id=approval_id,
            user_id=user_id,
            decision="approve",
            db=db,
            commit=False,
        )
        assert resolved.status == "expired"
        await db.rollback()


@pytest.mark.asyncio
async def test_resolve_approval_transactional_stale_interrupt_rolls_back(
    monkeypatch,
    approval_context,
):
    (
        service,
        _manager,
        _broker,
        run,
        _tool,
        _interrupt,
        _stream_calls,
        user_id,
        conversation_id,
    ) = await prepare_paused_run(monkeypatch, approval_context)

    approvals = await service.list_approvals(
        thread_id=conversation_id,
        run_id=run.id,
        user_id=user_id,
    )
    approval_id = approvals[0].approval_id

    # Persisted interrupt no longer matches the paused LangGraph interrupt.
    async with AsyncSessionLocal() as db:
        row = await db.get(ToolApproval, approval_id)
        assert row is not None
        row.interrupt_id = "stale-interrupt-id"
        await db.commit()

    async with AsyncSessionLocal() as db:
        with pytest.raises(ValueError, match="stale or no longer matches"):
            await service.resolve_approval(
                thread_id=conversation_id,
                run_id=run.id,
                approval_id=approval_id,
                user_id=user_id,
                decision="approve",
                db=db,
                commit=False,
            )
        await db.rollback()

    async with AsyncSessionLocal() as db:
        row = await db.get(ToolApproval, approval_id)
        assert row is not None
        assert row.status == "pending"


@pytest.mark.asyncio
async def test_execute_streams_ephemeral_events_directly_and_durable_through_outbox(
    monkeypatch,
    mock_message_persistence,
):
    from modules.outbox.protocol import is_durable_protocol_event

    class FakeOutboxSession:
        def __init__(self):
            self.commits = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def commit(self):
            self.commits += 1

        async def get(self, model, key):
            return None

    sessions = []

    def session_factory():
        session = FakeOutboxSession()
        sessions.append(session)
        return session

    enqueued = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "modules.agent_protocol.services.AsyncSessionLocal",
        session_factory,
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.enqueue_protocol_event",
        enqueued,
    )

    async def fake_stream_chat(agent, message, thread_id, resume=None):
        for index in range(5):
            yield {"type": "token", "content": f"token-{index}"}
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    broker = FakeEventBroker()
    service = AgentProtocolService(
        agent=object(),
        run_manager=FakeRunManager(),
        event_broker=broker,
        outbox_enabled=True,
    )

    await service._execute(
        run_id=uuid4(),
        thread_id=str(uuid4()),
        message="Stream tokens",
        user_id=uuid4(),
    )

    token_events = [
        event
        for event in broker.events
        if event.method == "messages"
        and event.params.data.get("event") == "content-block-delta"
    ]
    assert len(token_events) == 5
    assert enqueued.await_count == 2
    durable_events = [
        call.kwargs["event"] for call in enqueued.await_args_list
    ]
    assert all(is_durable_protocol_event(event) for event in durable_events)
    assert {
        event.params.data.get("type") or event.params.data.get("event")
        for event in durable_events
    } == {"activity_end", "completed"}
    assert [session.commits for session in sessions if session.commits] == [1, 1]


@pytest.mark.asyncio
async def test_execute_persists_usage_event_through_outbox(
    monkeypatch,
    mock_message_persistence,
):
    class FakeOutboxSession:
        def __init__(self):
            self.commits = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def commit(self):
            self.commits += 1

        async def get(self, model, key):
            return None

    sessions = []

    def session_factory():
        session = FakeOutboxSession()
        sessions.append(session)
        return session

    enqueued_usage = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "modules.agent_protocol.services.AsyncSessionLocal",
        session_factory,
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.enqueue_usage_event",
        enqueued_usage,
    )

    async def fake_stream_chat(agent, message, thread_id, resume=None):
        yield {
            "type": "usage",
            "invocation_id": "inv-1",
            "provider": "openrouter",
            "model": "google/gemini-3.8-flash",
            "usage_source": "api_response",
            "usage_metadata": {
                "input_tokens": 100,
                "output_tokens": 20,
            },
            "recorded_at": "2026-01-01T00:00:00+00:00",
        }
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    service = AgentProtocolService(
        agent=object(),
        run_manager=FakeRunManager(),
        event_broker=FakeEventBroker(),
        outbox_enabled=False,
    )
    run_id = uuid4()
    user_id = uuid4()
    thread_id = uuid4()

    await service._execute(
        run_id=run_id,
        thread_id=str(thread_id),
        message="Hello",
        user_id=user_id,
    )

    enqueued_usage.assert_awaited_once()
    kwargs = enqueued_usage.await_args.kwargs
    assert kwargs["dedupe_key"] == "usage:inv-1"
    assert kwargs["event_type"] == "usage.event"
    assert kwargs["payload"]["invocation_id"] == "inv-1"
    assert kwargs["payload"]["run_id"] == str(run_id)
    assert kwargs["payload"]["user_id"] == str(user_id)
    assert kwargs["payload"]["conversation_id"] == str(thread_id)
    assert kwargs["payload"]["provider"] == "openrouter"
    assert kwargs["payload"]["model"] == "google/gemini-3.8-flash"
    assert kwargs["payload"]["usage_metadata"]["input_tokens"] == 100
    assert kwargs["payload"]["recorded_at"] == "2026-01-01T00:00:00+00:00"
    assert any(session.commits >= 1 for session in sessions)
