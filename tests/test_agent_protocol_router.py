from uuid import uuid4


import pytest
from httpx import ASGITransport, AsyncClient
from fastapi import FastAPI

from modules.agent_protocol.router import router
from modules.authentication.dependencies import get_current_user
from modules.conversations.services import ConversationNotFoundError, get_conversation
from modules.runs.manager import Run, RunStatus
from modules.agent_protocol.schemas import ProtocolEvent
from modules.agent_protocol.redis_broker import ReplayGapError

from unittest.mock import AsyncMock, Mock


@pytest.fixture
def test_app(monkeypatch):
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    user = Mock()
    user.id = uuid4()

    async def mock_current_user():
        return user

    app.dependency_overrides[get_current_user] = mock_current_user

    return app, user


@pytest.fixture
async def client(test_app):
    app, _ = test_app

    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client


@pytest.mark.asyncio
async def test_start_run_success(client, test_app, monkeypatch):
    app, user = test_app

    thread_id = uuid4()
    run_id = uuid4()

    async def mock_get_conversation(db, user_id, conversation_id):
        assert user_id == user.id
        assert conversation_id == thread_id
        return Mock(id=thread_id, user_id=user_id)

    mock_service = Mock()
    mock_service.start_run = AsyncMock(return_value=run_id)

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        mock_get_conversation,
    )

    app.state.agent_protocol_service = mock_service

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs",
        headers={"x-request-id": "test-request-42"},
        json={
            "id": 1,
            "method": "run.start",
            "params": {
                "assistantId": "agentos-supervisor",
                "input": {"messages": [{"role": "user", "content": "Hello AgentOS"}]},
            },
        },
    )

    assert response.status_code == 202
    assert response.json()["type"] == "success"
    assert response.json()["id"] == 1
    assert response.json()["result"]["runId"] == str(run_id)

    mock_service.start_run.assert_awaited_once()

    mock_service.start_run.assert_awaited_once_with(
        thread_id=str(thread_id),
        input_data={"messages": [{"role": "user", "content": "Hello AgentOS"}]},
        user_id=user.id,
        request_id="test-request-42",
    )


@pytest.mark.asyncio
async def test_start_run_conversation_not_found(client, test_app, monkeypatch):
    app, _ = test_app
    thread_id = uuid4()

    async def mock_get_conversation(db, user_id, conversation_id):
        raise ConversationNotFoundError("Conversation not found")

    mock_service = Mock()
    app.state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        mock_get_conversation,
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs",
        json={
            "id": 1,
            "method": "run.start",
            "params": {
                "assistantId": "agentos-supervisor",
                "input": {"messages": [{"role": "user", "content": "Hello"}]},
            },
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found"

    mock_service.start_run.assert_not_called()


@pytest.mark.asyncio
async def test_stream_run_events_success(client, test_app, monkeypatch):
    app, user = test_app

    thread_id = uuid4()
    run_id = uuid4()

    async def mock_get_conversation(db, user_id, conversation_id):
        return Mock(id=thread_id, user_id=user_id)

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        mock_get_conversation,
    )

    mock_run = Mock()
    mock_run.thread_id = thread_id

    mock_run_manager = Mock()

    mock_run_manager.get_run = AsyncMock(return_value=mock_run)

    app.state.run_manager = mock_run_manager

    events = [
        ProtocolEvent(
            type="event",
            seq=1,
            eventId=str(uuid4()),
            method="lifecycle",
            params={
                "namespace": [],
                "timestamp": 123456789,
                "data": {
                    "event": "started",
                    "graphName": "agentos-supervisor",
                },
            },
        ),
        ProtocolEvent(
            type="event",
            seq=2,
            eventId=str(uuid4()),
            method="lifecycle",
            params={
                "namespace": [],
                "timestamp": 123456790,
                "data": {
                    "event": "completed",
                    "graphName": "agentos-supervisor",
                },
            },
        ),
    ]

    class FakeEventBroker:
        async def subscribe(self, thread_id, run_id, since=0):
            for event in events:
                yield event

    app.state.event_broker = FakeEventBroker()

    response = await client.get(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/events"
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    assert "id: 1" in response.text
    assert "id: 2" in response.text
    assert '"event":"started"' in response.text
    assert '"event":"completed"' in response.text

    mock_run_manager.get_run.assert_awaited_once_with(run_id)


@pytest.mark.asyncio
async def test_stream_run_events_wrong_thread(client, test_app, monkeypatch):
    app, _ = test_app

    thread_id = uuid4()
    run_id = uuid4()

    async def mock_get_conversation(db, user_id, conversation_id):
        return Mock(id=thread_id, user_id=user_id)

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        mock_get_conversation,
    )

    # This run belongs to a different thread.
    mock_run = Mock()
    mock_run.thread_id = str(uuid4())

    mock_run_manager = Mock()
    mock_run_manager.get_run = AsyncMock(return_value=mock_run)

    app.state.run_manager = mock_run_manager

    response = await client.get(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/events"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Run not found"

    mock_run_manager.get_run.assert_awaited_once_with(run_id)


@pytest.mark.asyncio
async def test_stream_run_events_replay_gap(client, test_app, monkeypatch):
    app, _ = test_app

    thread_id = uuid4()
    run_id = uuid4()

    async def mock_get_conversation(db, user_id, conversation_id):
        return Mock(id=thread_id, user_id=user_id)

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        mock_get_conversation,
    )

    mock_run = Mock()
    mock_run.thread_id = thread_id

    mock_run_manager = Mock()
    mock_run_manager.get_run = AsyncMock(return_value=mock_run)

    app.state.run_manager = mock_run_manager

    class FakeEventBroker:
        async def subscribe(self, thread_id, run_id, since=0):
            raise ReplayGapError(
                requested_since=since,
                earliest_available=10,
            )
            yield

    app.state.event_broker = FakeEventBroker()

    response = await client.get(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/events?since=5"
    )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "Replay gap detected" in response.text


@pytest.mark.asyncio
async def test_cancel_run_successfully(client, test_app, monkeypatch):
    from uuid import uuid4
    from unittest.mock import Mock

    thread_id = uuid4()
    run_id = uuid4()

    mock_service = Mock()
    mock_service.cancel_run = AsyncMock(return_value=None)

    test_app[0].state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=Mock()),
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/cancel"
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "message": "Cancellation requested",
    }

    mock_service.cancel_run.assert_awaited_once_with(
        thread_id=str(thread_id),
        run_id=run_id,
    )


@pytest.mark.asyncio
async def test_cancel_run_not_found(client, test_app, monkeypatch):
    from uuid import uuid4
    from unittest.mock import Mock

    thread_id = uuid4()
    run_id = uuid4()

    mock_service = Mock()
    mock_service.cancel_run.side_effect = ValueError("Run not found")
    test_app[0].state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=Mock()),
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/cancel"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Run not found"


@pytest.mark.asyncio
async def test_cancel_completed_run_returns_conflict(client, test_app, monkeypatch):
    from uuid import uuid4
    from unittest.mock import Mock

    thread_id = uuid4()
    run_id = uuid4()

    mock_service = Mock()
    mock_service.cancel_run.side_effect = ValueError(
        "Only running runs can be cancelled"
    )
    test_app[0].state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=Mock()),
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/cancel"
    )

    assert response.status_code == 409
    assert response.json()["detail"] == ("Only running runs can be cancelled")


@pytest.mark.asyncio
async def test_cancel_run_conversation_not_found(client, test_app, monkeypatch):
    from uuid import uuid4
    from unittest.mock import Mock

    from modules.conversations.services import ConversationNotFoundError

    thread_id = uuid4()
    run_id = uuid4()

    mock_service = Mock()
    test_app[0].state.agent_protocol_service = mock_service

    async def raise_not_found(*args, **kwargs):
        raise ConversationNotFoundError("Conversation not found")

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        raise_not_found,
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/cancel"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found"

    mock_service.cancel_run.assert_not_called()


@pytest.mark.asyncio
async def test_list_run_approvals_success(client, test_app, monkeypatch):
    from datetime import datetime, timezone

    from modules.agent_protocol.schemas import ToolApprovalResponse

    app, user = test_app
    thread_id = uuid4()
    run_id = uuid4()
    now = datetime.now(timezone.utc)

    approval = ToolApprovalResponse(
        approval_id=uuid4(),
        run_id=run_id,
        conversation_id=thread_id,
        provider="github",
        integration_name="My GitHub",
        tool_name="create_issue",
        summary="Create a GitHub issue",
        arguments={"title": "Bug"},
        allowed_decisions=["approve", "reject", "respond"],
        status="pending",
        created_at=now,
        expires_at=now,
    )

    mock_service = Mock()
    mock_service.list_approvals = AsyncMock(return_value=[approval])
    app.state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=Mock()),
    )

    response = await client.get(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/approvals"
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["approvals"]) == 1
    assert payload["approvals"][0]["tool_name"] == "create_issue"
    assert payload["approvals"][0]["allowed_decisions"] == [
        "approve",
        "reject",
        "respond",
    ]

    mock_service.list_approvals.assert_awaited_once_with(
        thread_id=thread_id,
        run_id=run_id,
        user_id=user.id,
    )


@pytest.mark.asyncio
async def test_resolve_run_approval_success(client, test_app, monkeypatch):
    from datetime import datetime, timezone

    from modules.agent_protocol.schemas import ToolApprovalResponse

    app, user = test_app
    thread_id = uuid4()
    run_id = uuid4()
    approval_id = uuid4()
    now = datetime.now(timezone.utc)

    resolved = ToolApprovalResponse(
        approval_id=approval_id,
        run_id=run_id,
        conversation_id=thread_id,
        provider="github",
        integration_name=None,
        tool_name="create_issue",
        summary="Create a GitHub issue",
        arguments={},
        allowed_decisions=["approve", "reject", "respond"],
        status="answered",
        created_at=now,
        expires_at=now,
    )

    mock_service = Mock()
    mock_service.resolve_approval = AsyncMock(return_value=resolved)
    app.state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=Mock()),
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/approvals/{approval_id}",
        json={"decision": "respond", "message": "Done manually"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "answered"

    mock_service.resolve_approval.assert_awaited_once_with(
        thread_id=thread_id,
        run_id=run_id,
        approval_id=approval_id,
        user_id=user.id,
        decision="respond",
        message="Done manually",
    )


@pytest.mark.asyncio
async def test_resolve_run_approval_error_mapping(client, test_app, monkeypatch):
    app, _ = test_app
    thread_id = uuid4()
    run_id = uuid4()
    approval_id = uuid4()

    mock_service = Mock()
    mock_service.resolve_approval = AsyncMock(
        side_effect=ValueError("This decision is not allowed for this tool")
    )
    app.state.agent_protocol_service = mock_service

    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=Mock()),
    )

    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/approvals/{approval_id}",
        json={"decision": "respond", "message": "Nope"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "This decision is not allowed for this tool"

    mock_service.resolve_approval.side_effect = ValueError("Approval is stale or no longer matches the paused tool call")
    response = await client.post(
        f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/approvals/{approval_id}",
        json={"decision": "approve"},
    )
    assert response.status_code == 409
