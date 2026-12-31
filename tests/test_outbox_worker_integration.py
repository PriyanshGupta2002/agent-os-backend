import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.config import settings
from evals.harness import ai_message, patched_scripted_models
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.models import User
from modules.chat.models import Message
from modules.conversations.models import Conversation
from modules.outbox.events import USAGE_EVENT
from modules.outbox.handlers import handle_usage_event
from modules.outbox.models import OutboxEvent
from modules.outbox.store import enqueue_outbox_event
from modules.outbox.worker import OutboxDispatcher, OutboxWorker
from modules.runs.models import Run
from modules.usage.models import LlmUsageEvent


def _event_args():
    return {
        "dedupe_key": f"worker-test-{uuid4()}",
        "event_type": "test.event",
        "aggregate_type": "run",
        "aggregate_id": uuid4(),
        "payload": {"synthetic": True, "id": str(uuid4())},
    }


@pytest.mark.asyncio
async def test_worker_delivery_sets_published_status_and_timestamps(
    db_session,
    test_session_factory,
):
    args = _event_args()
    event_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()
    received = []

    async def handler(event):
        received.append(event)

    dispatcher = OutboxDispatcher()
    dispatcher.register("test.event", handler)
    worker = OutboxWorker(dispatcher, session_factory=test_session_factory)

    assert await worker.process_batch() == 1
    assert len(received) == 1
    assert received[0].id == event_id

    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is not None
    assert row.dead_lettered_at is None
    assert row.locked_until is None
    assert row.lock_token is None
    assert row.last_error is None
    assert row.attempts == 1
    assert row.updated_at is not None


@pytest.mark.asyncio
async def test_worker_crash_preserves_event_for_reclaim_and_retry(
    db_session,
    test_session_factory,
    monkeypatch,
):
    monkeypatch.setattr(settings, "outbox_lease_seconds", 0)
    args = _event_args()
    event_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()

    async def crashing_handler(event):
        raise asyncio.CancelledError()

    dispatcher = OutboxDispatcher()
    dispatcher.register("test.event", crashing_handler)
    worker = OutboxWorker(dispatcher, session_factory=test_session_factory)
    with pytest.raises(asyncio.CancelledError):
        await worker.process_batch()

    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is None
    assert row.dead_lettered_at is None
    assert row.attempts == 1

    recovered = []

    async def success_handler(event):
        recovered.append(event)

    retry_worker = OutboxWorker(
        type(dispatcher)(),
        session_factory=test_session_factory,
    )
    retry_worker.dispatcher.register("test.event", success_handler)
    assert await retry_worker.process_batch() == 1
    assert len(recovered) == 1

    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is not None
    assert row.attempts == 2
    assert row.lock_token is None
    assert row.locked_until is None


@pytest.mark.asyncio
async def test_duplicate_delivery_is_safe_with_idempotent_consumer(
    db_session,
    test_session_factory,
    monkeypatch,
):
    monkeypatch.setattr(settings, "outbox_lease_seconds", 0)
    args = _event_args()
    event_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()

    deliveries = []
    effects = []
    seen = set()

    async def idempotent_consumer(event):
        deliveries.append(event.id)
        if event.id not in seen:
            seen.add(event.id)
            effects.append(event.payload["id"])

    dispatcher = OutboxDispatcher()
    dispatcher.register("test.event", idempotent_consumer)
    first_worker = OutboxWorker(dispatcher, session_factory=test_session_factory)

    async def crash_before_publish(event):
        raise RuntimeError("simulated crash before mark published")

    monkeypatch.setattr(first_worker, "_mark_published", crash_before_publish)
    with pytest.raises(RuntimeError, match="simulated crash"):
        await first_worker.process_batch()

    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is None
    assert row.attempts == 1

    second_worker = OutboxWorker(dispatcher, session_factory=test_session_factory)
    assert await second_worker.process_batch() == 1
    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is not None
    assert row.attempts == 2
    assert len(deliveries) == 2
    assert len(effects) == 1


@pytest.mark.asyncio
async def test_worker_retry_exhaustion_dead_letters_event(
    db_session,
    test_session_factory,
    monkeypatch,
):
    monkeypatch.setattr(settings, "outbox_max_attempts", 2)
    monkeypatch.setattr(settings, "outbox_retry_base_seconds", 0)
    monkeypatch.setattr(settings, "outbox_retry_max_seconds", 0)
    args = _event_args()
    event_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()

    async def failing_handler(event):
        raise RuntimeError("synthetic downstream failure")

    dispatcher = OutboxDispatcher()
    dispatcher.register("test.event", failing_handler)
    worker = OutboxWorker(dispatcher, session_factory=test_session_factory)

    assert await worker.process_batch() == 1
    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.dead_lettered_at is None
    assert row.published_at is None
    assert row.attempts == 1
    assert "synthetic downstream failure" in row.last_error

    assert await worker.process_batch() == 1
    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.dead_lettered_at is not None
    assert row.published_at is None
    assert row.attempts == 2
    assert row.lock_token is None
    assert row.locked_until is None
    assert "synthetic downstream failure" in row.last_error
    assert row.updated_at is not None

    assert await worker.process_batch() == 0


@pytest.mark.asyncio
async def test_rolled_back_transaction_leaves_no_outbox_event(test_engine):
    sessions = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    args = _event_args()
    async with sessions() as db:
        await enqueue_outbox_event(db, **args)
        await db.rollback()

    async with sessions() as db:
        count = await db.scalar(
            select(func.count())
            .select_from(OutboxEvent)
            .where(OutboxEvent.dedupe_key == args["dedupe_key"])
        )
    assert count == 0

    committed_id = None
    try:
        async with sessions() as db:
            committed_id = await enqueue_outbox_event(db, **args)
            await db.commit()
        async with sessions() as db:
            stored = await db.scalar(
                select(OutboxEvent).where(
                    OutboxEvent.dedupe_key == args["dedupe_key"]
                )
            )
        assert stored is not None
        assert stored.id == committed_id
        assert stored.published_at is None
    finally:
        if committed_id is not None:
            async with sessions() as db:
                await db.execute(
                    delete(OutboxEvent).where(OutboxEvent.id == committed_id)
                )
                await db.commit()


@pytest.mark.asyncio
async def test_usage_outbox_event_from_real_agent_invocation_is_delivered(
    monkeypatch,
    test_session_factory,
):
    import modules.agent_protocol.services as protocol_services
    import modules.usage.services as usage_services
    from langgraph.checkpoint.memory import MemorySaver

    async with test_session_factory() as db:
        user = User(
            email=f"usage-worker-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()
        conversation = Conversation(
            user_id=user.id,
            title="Actual Invocation Usage",
        )
        db.add(conversation)
        await db.flush()
        run = Run(
            thread_id=conversation.id,
            status="running",
        )
        db.add(run)
        await db.commit()
        await db.refresh(user)
        await db.refresh(conversation)
        await db.refresh(run)
        user_id = user.id
        conversation_id = conversation.id
        run_id = run.id

    class RecordingBroker:
        async def publish(self, thread_id, event, run_id):
            return event

    service = AgentProtocolService(
        agent=None,
        run_manager=SimpleNamespace(
            get_run=AsyncMock(
                return_value=SimpleNamespace(partial_response=None)
            )
        ),
        event_broker=RecordingBroker(),
        checkpointer=MemorySaver(),
        outbox_enabled=False,
    )
    monkeypatch.setattr(
        protocol_services,
        "AsyncSessionLocal",
        test_session_factory,
    )
    monkeypatch.setattr(usage_services, "AsyncSessionLocal", test_session_factory)
    monkeypatch.setattr(
        protocol_services,
        "build_user_integration_tools",
        AsyncMock(return_value=[]),
    )

    def script(model_name, index, messages):
        return ai_message(
            "Synthetic usage answer.",
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 45,
                "total_tokens": 165,
                "output_token_details": {"reasoning": 15},
            },
        )

    with patched_scripted_models(script):
        await service._execute(
            run_id=run_id,
            thread_id=str(conversation_id),
            message="Say something synthetic.",
            user_id=user_id,
        )

    async with test_session_factory() as db:
        usage_event = await db.scalar(
            select(OutboxEvent).where(
                OutboxEvent.event_type == USAGE_EVENT,
                OutboxEvent.aggregate_id == user_id,
            )
        )
    assert usage_event is not None
    invocation_id = usage_event.payload["invocation_id"]
    assert usage_event.payload["run_id"] == str(run_id)
    assert usage_event.payload["conversation_id"] == str(conversation_id)
    assert usage_event.payload["usage_metadata"]["input_tokens"] == 120

    dispatcher = OutboxDispatcher()
    dispatcher.register(USAGE_EVENT, handle_usage_event)
    worker = OutboxWorker(dispatcher, session_factory=test_session_factory)
    assert await worker.process_batch(event_types=[USAGE_EVENT]) == 1

    async with test_session_factory() as db:
        usage_rows = (
            await db.execute(
                select(LlmUsageEvent).where(
                    LlmUsageEvent.invocation_id == invocation_id
                )
            )
        ).scalars().all()
        stored_event = await db.get(OutboxEvent, usage_event.id)
        assistant = (
            await db.execute(
                select(Message).where(
                    Message.run_id == run_id,
                    Message.role == "assistant",
                )
            )
        ).scalar_one()
    assert len(usage_rows) == 1
    usage_row = usage_rows[0]
    assert usage_row.run_id == run_id
    assert usage_row.conversation_id == conversation_id
    assert usage_row.input_tokens == 120
    assert usage_row.output_tokens == 45
    assert usage_row.reasoning_tokens == 15
    assert stored_event.published_at is not None
    assert assistant.content == "Synthetic usage answer."
