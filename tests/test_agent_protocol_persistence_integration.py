import pytest
from types import SimpleNamespace
from uuid import uuid4

from modules.agent_protocol.services import AgentProtocolService
from modules.agent_protocol.schemas import ProtocolEvent
from modules.conversations.models import Conversation
from modules.authentication.models import User
from modules.chat.services import get_conversation_messages
from modules.runs.models import Run
from modules.runs.manager import RunManager


class FakeEventBroker:
    def __init__(self):
        self.events = []

    async def publish(self, thread_id: str, event: ProtocolEvent, run_id: str):
        self.events.append(
            {
                "thread_id": thread_id,
                "event": event,
                "run_id": run_id,
            }
        )
        return event


@pytest.mark.asyncio
async def test_agent_protocol_persists_user_and_assistant_messages(
    db_session,
    test_session_factory,
    monkeypatch,
):
    # Arrange: create user and conversation
    user = User(
        email="agent-protocol-test@example.com",
        hashed_password="test-hash",
    )
    db_session.add(user)
    await db_session.flush()

    conversation = Conversation(
        user_id=user.id,
        title="Agent Protocol Integration",
    )
    db_session.add(conversation)
    await db_session.flush()

    # Use the test database session factory
    monkeypatch.setattr(
        "modules.agent_protocol.services.AsyncSessionLocal",
        test_session_factory,
    )

    class FakeAgent:
        async def aget_state(self, config):
            return SimpleNamespace(tasks=[])

    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        lambda **kwargs: FakeAgent(),
    )

    # Mock the agent stream
    async def fake_stream_chat(agent, message, thread_id, resume=None):
        yield {"type": "token", "content": "Hello "}
        yield {"type": "token", "content": "from AgentOS"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    broker = FakeEventBroker()
    run_manager = RunManager()

    service = AgentProtocolService(
        agent=None,
        run_manager=run_manager,
        event_broker=broker,
    )

    # Act: execute the actual persistence flow
    run_id = uuid4()

    # Create a Run row so message.run_id FK is satisfied
    db_session.add(
        Run(id=run_id, thread_id=conversation.id, status="running")
    )
    await db_session.flush()

    await service._execute(
        run_id=run_id,
        thread_id=str(conversation.id),
        message="Hello AgentOS",
        user_id=user.id,
    )

    # Assert: verify persisted messages
    messages = await get_conversation_messages(
        db_session,
        conversation.id,
    )

    assert len(messages) == 2

    assert messages[0].role == "user"
    assert messages[0].content == "Hello AgentOS"

    assert messages[1].role == "assistant"
    assert messages[1].content == "Hello from AgentOS"

    # Verify events were published
    assert len(broker.events) > 0
    assert all(event["run_id"] == str(run_id) for event in broker.events)
