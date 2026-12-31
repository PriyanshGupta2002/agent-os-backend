import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.config import settings
from db.session import get_db
from modules.agent_protocol.event_normalizer import (
    normalize_run_lifecycle_event,
    normalize_token_event,
)
from modules.agent_protocol.router import router as agent_protocol_router
from modules.agent_protocol.schemas import EventParams, ProtocolEvent
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.dependencies import get_current_user
from modules.outbox.models import OutboxEvent
from modules.outbox.store import (
    claim_outbox_events,
    enqueue_outbox_event,
    mark_outbox_published,
    retry_outbox_event,
)
from modules.outbox.worker import OutboxDispatcher, OutboxWorker


def _run_event_args(run_id, dedupe_suffix):
    return {
        "dedupe_key": f"ordering-{run_id}-{dedupe_suffix}-{uuid4()}",
        "event_type": "agent.protocol_event",
        "aggregate_type": "run",
        "aggregate_id": run_id,
        "payload": {
            "thread_id": str(uuid4()),
            "run_id": str(run_id),
            "step": dedupe_suffix,
        },
    }


@pytest.mark.asyncio
async def test_outbox_claim_blocks_later_events_for_same_run(db_session):
    run_id = uuid4()
    other_run_id = uuid4()
    first_id = await enqueue_outbox_event(
        db_session,
        **_run_event_args(run_id, "first"),
    )
    second_id = await enqueue_outbox_event(
        db_session,
        **_run_event_args(run_id, "terminal"),
    )
    other_id = await enqueue_outbox_event(
        db_session,
        **_run_event_args(other_run_id, "other"),
    )
    await db_session.commit()

    claimed = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        ordered_aggregate_types=("run",),
    )
    await db_session.commit()
    assert [event.id for event in claimed] == [first_id, other_id]
    assert second_id not in {event.id for event in claimed}

    # First event fails and is scheduled for retry; the terminal event for the
    # same run must remain unclaimable, while other runs are not blocked.
    assert await retry_outbox_event(
        db_session,
        event_id=first_id,
        lock_token=claimed[0].lock_token,
        attempts=claimed[0].attempts,
        error="synthetic delayed delivery",
        base_seconds=30,
        max_seconds=30,
    )
    await db_session.commit()
    assert await mark_outbox_published(
        db_session,
        event_id=other_id,
        lock_token=claimed[1].lock_token,
    )
    await db_session.commit()

    blocked = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        ordered_aggregate_types=("run",),
    )
    assert blocked == []

    # Move the retry due now, publish first, then the terminal event is free.
    event = await db_session.get(OutboxEvent, first_id)
    await db_session.refresh(event)
    event.available_at = event.updated_at
    await db_session.commit()
    claimed_first = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        ordered_aggregate_types=("run",),
    )
    await db_session.commit()
    assert [item.id for item in claimed_first] == [first_id]
    assert await mark_outbox_published(
        db_session,
        event_id=first_id,
        lock_token=claimed_first[0].lock_token,
    )
    await db_session.commit()

    claimed_terminal = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        ordered_aggregate_types=("run",),
    )
    await db_session.commit()
    assert [item.id for item in claimed_terminal] == [second_id]


@pytest.mark.asyncio
async def test_concurrent_claimers_do_not_claim_the_same_run_head(
    test_engine,
):
    sessions = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    run_id = uuid4()
    thread_id = uuid4()
    async with sessions() as db:
        first_id = await enqueue_outbox_event(
            db,
            dedupe_key=f"concurrent-{run_id}-first-{uuid4()}",
            event_type="agent.protocol_event",
            aggregate_type="run",
            aggregate_id=run_id,
            payload={"thread_id": str(thread_id)},
        )
        await enqueue_outbox_event(
            db,
            dedupe_key=f"concurrent-{run_id}-second-{uuid4()}",
            event_type="agent.protocol_event",
            aggregate_type="run",
            aggregate_id=run_id,
            payload={"thread_id": str(thread_id)},
        )
        await db.commit()

    async def claim_once():
        async with sessions() as db:
            claimed = await claim_outbox_events(
                db,
                limit=2,
                lease_seconds=30,
                ordered_aggregate_types=("run",),
            )
            await db.commit()
            return [item.id for item in claimed]

    try:
        results = await asyncio.gather(claim_once(), claim_once())
        claimed_ids = [event_id for result in results for event_id in result]
        assert claimed_ids.count(first_id) == 1
        assert len(claimed_ids) == 1
    finally:
        async with sessions() as db:
            await db.execute(
                delete(OutboxEvent).where(OutboxEvent.aggregate_id == run_id)
            )
            await db.commit()


@pytest.mark.asyncio
async def test_worker_does_not_publish_terminal_after_predecessor_failure(
    db_session,
    test_session_factory,
    monkeypatch,
):
    monkeypatch.setattr(settings, "outbox_retry_base_seconds", 0)
    monkeypatch.setattr(settings, "outbox_retry_max_seconds", 0)
    run_id = uuid4()
    await enqueue_outbox_event(
        db_session,
        dedupe_key=f"worker-order-{run_id}-first-{uuid4()}",
        event_type="ordering.test",
        aggregate_type="run",
        aggregate_id=run_id,
        payload={"step": "first"},
    )
    await enqueue_outbox_event(
        db_session,
        dedupe_key=f"worker-order-{run_id}-terminal-{uuid4()}",
        event_type="ordering.test",
        aggregate_type="run",
        aggregate_id=run_id,
        payload={"step": "terminal"},
    )
    await db_session.commit()

    attempts = []
    calls = []

    async def handler(event):
        attempts.append(event.payload["step"])
        if event.payload["step"] == "first" and attempts.count("first") == 1:
            raise RuntimeError("synthetic first-event failure")
        calls.append(event.payload["step"])

    dispatcher = OutboxDispatcher()
    dispatcher.register("ordering.test", handler)
    worker = OutboxWorker(dispatcher, session_factory=test_session_factory)

    assert await worker.process_batch(event_types=["ordering.test"]) == 1
    assert calls == []
    assert await worker.process_batch(event_types=["ordering.test"]) == 1
    assert calls == ["first"]
    assert await worker.process_batch(event_types=["ordering.test"]) == 1
    assert calls == ["first", "terminal"]


class DedupeBroker:
    def __init__(self):
        self.events = []
        self.by_event_id = {}

    async def publish(
        self,
        thread_id,
        event,
        run_id,
        *,
        event_id=None,
        dedupe_key=None,
        dedupe_ttl_seconds=None,
    ):
        stable_id = event_id or event.event_id or str(uuid4())
        if stable_id in self.by_event_id:
            return self.by_event_id[stable_id]
        stored = event.model_copy(
            update={
                "event_id": stable_id,
                "seq": len(self.events) + 1,
            }
        )
        self.events.append(stored)
        self.by_event_id[stable_id] = stored
        return stored


@pytest.mark.asyncio
async def test_service_write_through_orders_cross_lane_events_and_dedupes_retries(
    monkeypatch,
):
    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def commit(self):
            return None

    enqueued = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "modules.agent_protocol.services.AsyncSessionLocal",
        lambda: FakeSession(),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.enqueue_protocol_event",
        enqueued,
    )
    broker = DedupeBroker()
    service = AgentProtocolService(
        agent=None,
        run_manager=SimpleNamespace(),
        event_broker=broker,
        outbox_enabled=True,
    )
    thread_id = str(uuid4())
    run_id = str(uuid4())

    await service._emit_event(
        thread_id,
        normalize_token_event({"content": "token-1"}),
        run_id,
    )
    await service._emit_event(
        thread_id,
        normalize_run_lifecycle_event("waiting_approval"),
        run_id,
    )
    await service._emit_event(
        thread_id,
        normalize_token_event({"content": "token-2"}),
        run_id,
    )
    await service._emit_event(
        thread_id,
        normalize_run_lifecycle_event("completed"),
        run_id,
    )

    def event_type(event):
        if event.params.data.get("event") == "content-block-delta":
            return (event.params.data.get("delta") or {}).get("text")
        return event.params.data.get("event")

    assert [event_type(event) for event in broker.events] == [
        "token-1",
        "waiting_approval",
        "token-2",
        "completed",
    ]
    assert [event.seq for event in broker.events] == [1, 2, 3, 4]
    assert enqueued.await_count == 2

    durable_calls = list(enqueued.await_args_list)
    # Delayed outbox publication (including reverse order) must dedupe by
    # event id and must not move or duplicate an already delivered event.
    for call in reversed(durable_calls):
        kwargs = call.kwargs
        stored_event = kwargs["event"]
        result = await broker.publish(
            kwargs["thread_id"],
            stored_event,
            kwargs["run_id"],
            event_id=stored_event.event_id,
            dedupe_key=kwargs["dedupe_key"],
        )
        assert result.event_id == stored_event.event_id

    assert [event_type(event) for event in broker.events] == [
        "token-1",
        "waiting_approval",
        "token-2",
        "completed",
    ]
    assert len(broker.events) == 4


class ReplayBroker:
    def __init__(self, events):
        self.events = events

    async def subscribe(self, thread_id, run_id, since=0):
        for event in self.events:
            if event.seq > since:
                yield event


@pytest.mark.asyncio
async def test_sse_reconnect_replays_from_cursor_without_duplicates(monkeypatch):
    events = [
        ProtocolEvent(
            type="event",
            seq=1,
            eventId=str(uuid4()),
            method="lifecycle",
            params=EventParams(
                timestamp=1,
                data={"event": "started", "graphName": "agentos-supervisor"},
            ),
        ),
        ProtocolEvent(
            type="event",
            seq=2,
            eventId=str(uuid4()),
            method="messages",
            params=EventParams(
                timestamp=2,
                data={
                    "event": "message-start",
                    "role": "ai",
                    "id": "message-1",
                },
            ),
        ),
        ProtocolEvent(
            type="event",
            seq=3,
            eventId=str(uuid4()),
            method="messages",
            params=EventParams(
                timestamp=3,
                data={
                    "event": "content-block-delta",
                    "index": 0,
                    "delta": {"type": "text-delta", "text": "done"},
                },
            ),
        ),
        ProtocolEvent(
            type="event",
            seq=4,
            eventId=str(uuid4()),
            method="lifecycle",
            params=EventParams(
                timestamp=4,
                data={"event": "completed", "graphName": "agentos-supervisor"},
            ),
        ),
    ]
    app = FastAPI()
    app.include_router(agent_protocol_router, prefix="/api/v1")
    thread_id = uuid4()
    run_id = uuid4()
    app.state.run_manager = SimpleNamespace(
        get_run=AsyncMock(
            return_value=SimpleNamespace(thread_id=thread_id)
        )
    )
    app.state.event_broker = ReplayBroker(events)

    async def fake_user():
        return SimpleNamespace(id=uuid4())

    async def fake_db():
        yield None

    app.dependency_overrides[get_current_user] = fake_user
    app.dependency_overrides[get_db] = fake_db
    monkeypatch.setattr(
        "modules.agent_protocol.router.get_conversation",
        AsyncMock(return_value=SimpleNamespace(id=thread_id)),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        replay = await client.get(
            f"/api/v1/agent-protocol/threads/{thread_id}/runs/{run_id}/events",
            params={"since": 2},
        )

    assert replay.status_code == 200
    assert "id: 3\n" in replay.text
    assert "id: 4\n" in replay.text
    assert "id: 1\n" not in replay.text
    assert "id: 2\n" not in replay.text
    data_lines = [
        line.removeprefix("data: ")
        for line in replay.text.splitlines()
        if line.startswith("data: ")
    ]
    import json

    payloads = [json.loads(line) for line in data_lines]
    assert [item["seq"] for item in payloads] == [3, 4]
    assert payloads[-1]["params"]["data"]["event"] == "completed"
