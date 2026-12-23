from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from modules.outbox.models import OutboxEvent
from modules.outbox.store import (
    calculate_retry_delay,
    claim_outbox_events,
    delete_published_outbox_events,
    enqueue_outbox_event,
    heartbeat_outbox_event,
    mark_outbox_published,
    retry_outbox_event,
)


def _event_args() -> dict:
    return {
        "dedupe_key": str(uuid4()),
        "event_type": "test.event",
        "aggregate_type": "run",
        "aggregate_id": uuid4(),
        "payload": {"run_id": str(uuid4())},
    }


async def test_enqueue_is_idempotent_by_dedupe_key(db_session):
    args = _event_args()

    first_id = await enqueue_outbox_event(db_session, **args)
    second_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()

    assert first_id is not None
    assert second_id is None
    count = await db_session.scalar(
        select(func.count())
        .select_from(OutboxEvent)
        .where(OutboxEvent.dedupe_key == args["dedupe_key"])
    )
    assert count == 1


async def test_claim_respects_availability_and_lease_reclamation(db_session):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    args = _event_args()
    await enqueue_outbox_event(
        db_session,
        **args,
        available_at=now - timedelta(seconds=1),
    )
    await db_session.commit()

    first = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        now=now,
    )
    await db_session.commit()

    assert len(first) == 1
    assert first[0].attempts == 1
    assert first[0].dedupe_key == args["dedupe_key"]

    locked = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        now=now + timedelta(seconds=10),
    )
    assert locked == []

    reclaimed = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        now=now + timedelta(seconds=31),
    )
    assert len(reclaimed) == 1
    assert reclaimed[0].attempts == 2
    assert reclaimed[0].lock_token != first[0].lock_token


async def test_stale_worker_cannot_complete_or_retry_reclaimed_event(db_session):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await enqueue_outbox_event(
        db_session,
        **_event_args(),
        available_at=now - timedelta(seconds=1),
    )
    await db_session.commit()
    first = (
        await claim_outbox_events(
            db_session,
            limit=1,
            lease_seconds=30,
            now=now,
        )
    )[0]
    await db_session.commit()
    second = (
        await claim_outbox_events(
            db_session,
            limit=1,
            lease_seconds=30,
            now=now + timedelta(seconds=31),
        )
    )[0]
    await db_session.commit()

    assert not await mark_outbox_published(
        db_session,
        event_id=first.id,
        lock_token=first.lock_token,
    )
    assert not await heartbeat_outbox_event(
        db_session,
        event_id=first.id,
        lock_token=first.lock_token,
        lease_seconds=30,
    )
    assert not await retry_outbox_event(
        db_session,
        event_id=first.id,
        lock_token=first.lock_token,
        attempts=1,
        error="stale",
        base_seconds=1,
        max_seconds=10,
    )
    assert await mark_outbox_published(
        db_session,
        event_id=second.id,
        lock_token=second.lock_token,
    )
    await db_session.commit()


async def test_heartbeat_extends_lease_and_retry_schedules_backoff(db_session):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await enqueue_outbox_event(
        db_session,
        **_event_args(),
        available_at=now - timedelta(seconds=1),
    )
    await db_session.commit()
    claimed = (
        await claim_outbox_events(
            db_session,
            limit=1,
            lease_seconds=30,
            now=now,
        )
    )[0]
    await db_session.commit()

    assert await heartbeat_outbox_event(
        db_session,
        event_id=claimed.id,
        lock_token=claimed.lock_token,
        lease_seconds=120,
        now=now + timedelta(seconds=20),
    )
    await db_session.commit()
    assert (
        await claim_outbox_events(
            db_session,
            limit=1,
            lease_seconds=30,
            now=now + timedelta(seconds=60),
        )
        == []
    )

    assert await retry_outbox_event(
        db_session,
        event_id=claimed.id,
        lock_token=claimed.lock_token,
        attempts=3,
        error="redis unavailable",
        base_seconds=2,
        max_seconds=5,
        now=now + timedelta(seconds=60),
    )
    await db_session.commit()
    event = await db_session.get(OutboxEvent, claimed.id)
    await db_session.refresh(event)
    assert event.last_error == "redis unavailable"
    assert event.locked_until is None
    assert event.lock_token is None
    assert event.available_at == now + timedelta(seconds=65)
    assert calculate_retry_delay(4, base_seconds=2, max_seconds=5) == 5

    assert (
        await claim_outbox_events(
            db_session,
            limit=1,
            lease_seconds=30,
            now=now + timedelta(seconds=64),
        )
        == []
    )
    assert len(
        await claim_outbox_events(
            db_session,
            limit=1,
            lease_seconds=30,
            now=now + timedelta(seconds=65),
        )
    ) == 1
    await db_session.commit()


async def test_delete_published_outbox_events_removes_only_old_published(
    db_session,
):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    published_old = _event_args()
    published_new = _event_args()
    pending = _event_args()
    for args in (published_old, published_new, pending):
        await enqueue_outbox_event(
            db_session,
            **args,
            available_at=now - timedelta(seconds=1),
        )
    await db_session.commit()
    claimed = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        now=now,
    )
    await db_session.commit()
    by_key = {event.dedupe_key: event for event in claimed}

    for args, published_at in (
        (published_old, now - timedelta(days=10)),
        (published_new, now - timedelta(days=1)),
    ):
        event = by_key[args["dedupe_key"]]
        assert await mark_outbox_published(
            db_session,
            event_id=event.id,
            lock_token=event.lock_token,
            now=published_at,
        )
        await db_session.commit()

    removed = await delete_published_outbox_events(
        db_session,
        published_before=now - timedelta(days=7),
    )
    await db_session.commit()
    assert removed == 1
    remaining = set(
        (await db_session.scalars(select(OutboxEvent.dedupe_key))).all()
    )
    assert remaining == {
        published_new["dedupe_key"],
        pending["dedupe_key"],
    }


async def test_outbox_worker_processes_and_marks_event_published(
    db_session,
    test_session_factory,
):
    from modules.outbox.worker import OutboxDispatcher, OutboxWorker

    args = _event_args()
    event_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()
    received = []

    async def handler(event):
        received.append(event)

    dispatcher = OutboxDispatcher()
    dispatcher.register("test.event", handler)
    worker = OutboxWorker(
        dispatcher,
        session_factory=test_session_factory,
    )
    assert await worker.process_batch() == 1
    assert len(received) == 1
    assert received[0].id == event_id

    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is not None
    assert row.last_error is None
    assert row.lock_token is None


async def test_outbox_worker_records_failure_and_backoff(
    db_session,
    test_session_factory,
):
    from modules.outbox.worker import OutboxDispatcher, OutboxWorker

    args = _event_args()
    event_id = await enqueue_outbox_event(db_session, **args)
    await db_session.commit()

    async def failing_handler(event):
        raise RuntimeError("downstream unavailable")

    dispatcher = OutboxDispatcher()
    dispatcher.register("test.event", failing_handler)
    worker = OutboxWorker(
        dispatcher,
        session_factory=test_session_factory,
    )
    assert await worker.process_batch() == 1

    row = await db_session.get(OutboxEvent, event_id)
    await db_session.refresh(row)
    assert row.published_at is None
    assert row.attempts == 1
    assert row.last_error == "RuntimeError: downstream unavailable"
    assert row.locked_until is None
    assert row.lock_token is None
    assert row.available_at is not None
    assert await worker.process_batch() == 0


async def test_claim_orders_events_with_same_availability_by_sequence(
    db_session,
):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    keys = [str(uuid4()) for _ in range(3)]
    for key in keys:
        await enqueue_outbox_event(
            db_session,
            dedupe_key=key,
            event_type="test.event",
            aggregate_type="run",
            aggregate_id=uuid4(),
            payload={"key": key},
            available_at=now - timedelta(seconds=1),
        )
    await db_session.commit()

    claimed = await claim_outbox_events(
        db_session,
        limit=10,
        lease_seconds=30,
        now=now,
    )
    await db_session.commit()

    assert [event.dedupe_key for event in claimed] == keys


async def test_retry_outbox_event_dead_letters_after_max_attempts(db_session):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    args = _event_args()
    event_id = await enqueue_outbox_event(
        db_session,
        **args,
        available_at=now - timedelta(seconds=1),
    )
    await db_session.commit()

    claimed = await claim_outbox_events(
        db_session,
        limit=1,
        lease_seconds=30,
        now=now,
    )
    await db_session.commit()
    assert len(claimed) == 1

    recorded = await retry_outbox_event(
        db_session,
        event_id=claimed[0].id,
        lock_token=claimed[0].lock_token,
        attempts=claimed[0].attempts,
        error="RuntimeError: downstream unavailable",
        base_seconds=1,
        max_seconds=10,
        now=now,
        max_attempts=1,
    )
    await db_session.commit()
    assert recorded is True

    row = await db_session.get(OutboxEvent, event_id)
    assert row is not None
    assert row.dead_lettered_at is not None
    assert row.lock_token is None
    assert row.locked_until is None

    remaining = await claim_outbox_events(
        db_session,
        limit=1,
        lease_seconds=30,
        now=now,
    )
    assert remaining == []


def test_dispatcher_assigns_lanes():
    from modules.outbox.worker import OutboxDispatcher

    dispatcher = OutboxDispatcher()

    async def handler(event):
        return None

    dispatcher.register("event.one", handler, lane="slow")
    dispatcher.register("event.two", handler)

    assert dispatcher.lanes() == {
        "slow": ("event.one",),
        "default": ("event.two",),
    }
