from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import delete, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from modules.outbox.models import OutboxEvent


@dataclass(frozen=True)
class OutboxEventSnapshot:
    id: UUID
    dedupe_key: str
    event_type: str
    aggregate_type: str
    aggregate_id: UUID | None
    payload: dict[str, Any]
    attempts: int
    lock_token: UUID


async def enqueue_outbox_event(
    db: AsyncSession,
    *,
    dedupe_key: str,
    event_type: str,
    aggregate_type: str,
    aggregate_id: UUID | None = None,
    payload: dict[str, Any],
    available_at: datetime | None = None,
) -> UUID | None:
    values: dict[str, Any] = {
        "id": uuid4(),
        "dedupe_key": dedupe_key,
        "event_type": event_type,
        "aggregate_type": aggregate_type,
        "aggregate_id": aggregate_id,
        "payload": payload,
    }
    if available_at is not None:
        values["available_at"] = available_at

    result = await db.execute(
        pg_insert(OutboxEvent)
        .values(**values)
        .on_conflict_do_nothing(index_elements=["dedupe_key"])
        .returning(OutboxEvent.id)
    )
    return result.scalar_one_or_none()


async def claim_outbox_events(
    db: AsyncSession,
    *,
    limit: int,
    lease_seconds: int,
    now: datetime | None = None,
    event_types: Sequence[str] | None = None,
    exclude_event_types: Sequence[str] | None = None,
    max_attempts: int | None = None,
    ordered_aggregate_types: Sequence[str] | None = None,
) -> list[OutboxEventSnapshot]:
    current = now or datetime.now(timezone.utc)
    conditions = [
        OutboxEvent.published_at.is_(None),
        OutboxEvent.dead_lettered_at.is_(None),
        OutboxEvent.available_at <= current,
        (OutboxEvent.locked_until.is_(None))
        | (OutboxEvent.locked_until <= current),
    ]
    if event_types is not None:
        conditions.append(OutboxEvent.event_type.in_(list(event_types)))
    if exclude_event_types:
        conditions.append(
            OutboxEvent.event_type.not_in(list(exclude_event_types))
        )
    if max_attempts is not None:
        conditions.append(OutboxEvent.attempts < max_attempts)
    if ordered_aggregate_types:
        earlier = aliased(OutboxEvent)
        conditions.append(
            ~exists().where(
                earlier.aggregate_type == OutboxEvent.aggregate_type,
                earlier.aggregate_id == OutboxEvent.aggregate_id,
                earlier.sequence < OutboxEvent.sequence,
                earlier.published_at.is_(None),
                earlier.dead_lettered_at.is_(None),
            )
        )

    result = await db.execute(
        select(OutboxEvent)
        .where(*conditions)
        .order_by(
            OutboxEvent.available_at.asc(),
            OutboxEvent.sequence.asc(),
            OutboxEvent.id.asc(),
        )
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    events = list(result.scalars().all())
    claimed: list[OutboxEventSnapshot] = []
    locked_until = current + timedelta(seconds=lease_seconds)
    for event in events:
        lock_token = uuid4()
        event.locked_until = locked_until
        event.lock_token = lock_token
        event.attempts = (event.attempts or 0) + 1
        event.updated_at = current
        claimed.append(
            OutboxEventSnapshot(
                id=event.id,
                dedupe_key=event.dedupe_key,
                event_type=event.event_type,
                aggregate_type=event.aggregate_type,
                aggregate_id=event.aggregate_id,
                payload=event.payload,
                attempts=event.attempts,
                lock_token=lock_token,
            )
        )
    return claimed


async def heartbeat_outbox_event(
    db: AsyncSession,
    *,
    event_id: UUID,
    lock_token: UUID,
    lease_seconds: int,
    now: datetime | None = None,
) -> bool:
    current = now or datetime.now(timezone.utc)
    result = await db.execute(
        update(OutboxEvent)
        .where(
            OutboxEvent.id == event_id,
            OutboxEvent.lock_token == lock_token,
            OutboxEvent.published_at.is_(None),
            OutboxEvent.dead_lettered_at.is_(None),
        )
        .values(
            locked_until=current + timedelta(seconds=lease_seconds),
            updated_at=current,
        )
        .returning(OutboxEvent.id)
    )
    return result.scalar_one_or_none() is not None


async def mark_outbox_published(
    db: AsyncSession,
    *,
    event_id: UUID,
    lock_token: UUID,
    now: datetime | None = None,
) -> bool:
    current = now or datetime.now(timezone.utc)
    result = await db.execute(
        update(OutboxEvent)
        .where(
            OutboxEvent.id == event_id,
            OutboxEvent.lock_token == lock_token,
            OutboxEvent.published_at.is_(None),
            OutboxEvent.dead_lettered_at.is_(None),
        )
        .values(
            published_at=current,
            locked_until=None,
            lock_token=None,
            last_error=None,
            updated_at=current,
        )
        .returning(OutboxEvent.id)
    )
    return result.scalar_one_or_none() is not None


def calculate_retry_delay(
    attempts: int,
    *,
    base_seconds: float,
    max_seconds: float,
) -> float:
    exponent = max(0, attempts - 1)
    return min(float(max_seconds), float(base_seconds) * (2**exponent))


async def retry_outbox_event(
    db: AsyncSession,
    *,
    event_id: UUID,
    lock_token: UUID,
    attempts: int,
    error: str,
    base_seconds: float,
    max_seconds: float,
    now: datetime | None = None,
    max_attempts: int | None = None,
) -> bool:
    current = now or datetime.now(timezone.utc)
    delay = calculate_retry_delay(
        attempts,
        base_seconds=base_seconds,
        max_seconds=max_seconds,
    )
    values: dict[str, Any] = {
        "available_at": current + timedelta(seconds=delay),
        "locked_until": None,
        "lock_token": None,
        "last_error": error[:4000],
        "updated_at": current,
    }
    if max_attempts is not None and attempts >= max_attempts:
        values["available_at"] = current
        values["dead_lettered_at"] = current

    result = await db.execute(
        update(OutboxEvent)
        .where(
            OutboxEvent.id == event_id,
            OutboxEvent.lock_token == lock_token,
            OutboxEvent.published_at.is_(None),
            OutboxEvent.dead_lettered_at.is_(None),
        )
        .values(**values)
        .returning(OutboxEvent.id)
    )
    return result.scalar_one_or_none() is not None


async def mark_outbox_dead_lettered(
    db: AsyncSession,
    *,
    event_id: UUID,
    lock_token: UUID,
    error: str,
    now: datetime | None = None,
) -> bool:
    current = now or datetime.now(timezone.utc)
    result = await db.execute(
        update(OutboxEvent)
        .where(
            OutboxEvent.id == event_id,
            OutboxEvent.lock_token == lock_token,
            OutboxEvent.published_at.is_(None),
            OutboxEvent.dead_lettered_at.is_(None),
        )
        .values(
            available_at=current,
            locked_until=None,
            lock_token=None,
            last_error=error[:4000],
            dead_lettered_at=current,
            updated_at=current,
        )
        .returning(OutboxEvent.id)
    )
    return result.scalar_one_or_none() is not None


async def mark_exhausted_outbox_events_dead_lettered(
    db: AsyncSession,
    *,
    max_attempts: int,
    now: datetime | None = None,
) -> int:
    """Dead-letter abandoned events whose workers died before recording failure."""
    current = now or datetime.now(timezone.utc)
    result = await db.execute(
        update(OutboxEvent)
        .where(
            OutboxEvent.published_at.is_(None),
            OutboxEvent.dead_lettered_at.is_(None),
            OutboxEvent.attempts >= max_attempts,
            (OutboxEvent.locked_until.is_(None))
            | (OutboxEvent.locked_until <= current),
        )
        .values(
            available_at=current,
            locked_until=None,
            lock_token=None,
            last_error=func.coalesce(
                OutboxEvent.last_error,
                "Maximum outbox delivery attempts exceeded",
            ),
            dead_lettered_at=current,
            updated_at=current,
        )
        .returning(OutboxEvent.id)
    )
    return len(list(result.scalars().all()))


async def delete_published_outbox_events(
    db: AsyncSession,
    *,
    published_before: datetime,
    batch_size: int = 500,
) -> int:
    ids_result = await db.execute(
        select(OutboxEvent.id)
        .where(
            OutboxEvent.published_at.is_not(None),
            OutboxEvent.published_at < published_before,
        )
        .limit(batch_size)
    )
    ids = list(ids_result.scalars().all())
    if not ids:
        return 0
    result = await db.execute(
        delete(OutboxEvent).where(OutboxEvent.id.in_(ids))
    )
    return result.rowcount or 0


async def delete_dead_lettered_outbox_events(
    db: AsyncSession,
    *,
    dead_lettered_before: datetime,
    batch_size: int = 500,
) -> int:
    ids_result = await db.execute(
        select(OutboxEvent.id)
        .where(
            OutboxEvent.published_at.is_(None),
            OutboxEvent.dead_lettered_at.is_not(None),
            OutboxEvent.dead_lettered_at < dead_lettered_before,
        )
        .limit(batch_size)
    )
    ids = list(ids_result.scalars().all())
    if not ids:
        return 0
    result = await db.execute(
        delete(OutboxEvent).where(OutboxEvent.id.in_(ids))
    )
    return result.rowcount or 0
