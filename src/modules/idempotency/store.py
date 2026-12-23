from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import delete, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from db.session import AsyncSessionLocal
from modules.idempotency.models import IdempotencyKey


@dataclass(frozen=True)
class IdempotencyRecord:
    id: UUID
    status: str
    request_hash: str
    response_status_code: int | None
    response_body: Any | None


@dataclass(frozen=True)
class ClaimResult:
    claimed: bool = False
    record_id: UUID | None = None
    replay: IdempotencyRecord | None = None
    conflict: bool = False
    in_progress: bool = False
    retry_after_seconds: int | None = None


def _to_record(row: IdempotencyKey) -> IdempotencyRecord:
    return IdempotencyRecord(
        id=row.id,
        status=row.status,
        request_hash=row.request_hash,
        response_status_code=row.response_status_code,
        response_body=row.response_body,
    )


def _is_lock_timeout(exc: DBAPIError) -> bool:
    orig = getattr(exc, "orig", None)
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    if sqlstate == "55P03":
        return True
    message = str(exc).lower()
    return "lock timeout" in message or "locknotavailable" in message


def _retry_after(locked_until: datetime, now: datetime) -> int:
    remaining = (locked_until - now).total_seconds()
    return max(1, math.ceil(remaining))


async def _set_local_lock_timeout(db: AsyncSession, value: str) -> None:
    await db.execute(
        text("SELECT set_config('lock_timeout', :value, true)"),
        {"value": value},
    )


async def _insert_claim(
    db: AsyncSession,
    *,
    user_id: UUID,
    scope: str,
    key_hash: str,
    request_hash: str,
    locked_until: datetime,
    expires_at: datetime,
) -> tuple[UUID | None, bool]:
    savepoint = await db.begin_nested()
    try:
        insert_result = await db.execute(
            pg_insert(IdempotencyKey)
            .values(
                id=uuid4(),
                user_id=user_id,
                scope=scope,
                key_hash=key_hash,
                request_hash=request_hash,
                status="in_progress",
                locked_until=locked_until,
                expires_at=expires_at,
            )
            .on_conflict_do_nothing(
                index_elements=["user_id", "scope", "key_hash"],
            )
            .returning(IdempotencyKey.id)
        )
        inserted_id = insert_result.scalar_one_or_none()
        await savepoint.commit()
        return inserted_id, False
    except DBAPIError as exc:
        await savepoint.rollback()
        if _is_lock_timeout(exc):
            return None, True
        raise


async def claim_idempotency_key_in_session(
    db: AsyncSession,
    *,
    user_id: UUID,
    scope: str,
    key_hash: str,
    request_hash: str,
    locked_until: datetime,
    expires_at: datetime,
) -> ClaimResult:
    wait_ms = max(1, int(settings.idempotency_wait_timeout_seconds * 1000))
    await _set_local_lock_timeout(db, f"{wait_ms}ms")
    try:
        for _ in range(3):
            now = datetime.now(timezone.utc)
            inserted_id, timed_out = await _insert_claim(
                db,
                user_id=user_id,
                scope=scope,
                key_hash=key_hash,
                request_hash=request_hash,
                locked_until=locked_until,
                expires_at=expires_at,
            )
            if timed_out:
                return ClaimResult(
                    in_progress=True,
                    retry_after_seconds=1,
                )
            if inserted_id is not None:
                return ClaimResult(claimed=True, record_id=inserted_id)

            existing_result = await db.execute(
                select(IdempotencyKey)
                .where(
                    IdempotencyKey.user_id == user_id,
                    IdempotencyKey.scope == scope,
                    IdempotencyKey.key_hash == key_hash,
                )
                .with_for_update()
            )
            existing = existing_result.scalar_one_or_none()
            if existing is None:
                continue

            if existing.expires_at <= now:
                await db.delete(existing)
                await db.flush()
                continue

            if existing.request_hash != request_hash:
                return ClaimResult(conflict=True)

            if existing.status == "completed":
                return ClaimResult(replay=_to_record(existing))

            if existing.status == "in_progress" and existing.locked_until > now:
                return ClaimResult(
                    in_progress=True,
                    retry_after_seconds=_retry_after(
                        existing.locked_until,
                        now,
                    ),
                )

            existing.request_hash = request_hash
            existing.status = "in_progress"
            existing.locked_until = locked_until
            existing.expires_at = expires_at
            existing.response_status_code = None
            existing.response_body = None
            existing.resource_id = None
            existing.updated_at = now
            await db.flush()
            return ClaimResult(claimed=True, record_id=existing.id)

        raise RuntimeError("Could not claim idempotency key after retries")
    finally:
        await _set_local_lock_timeout(db, "0")


async def complete_idempotency_key_in_session(
    db: AsyncSession,
    record_id: UUID,
    *,
    status_code: int,
    response_body: Any | None,
    resource_id: UUID | None = None,
) -> bool:
    result = await db.execute(
        update(IdempotencyKey)
        .where(
            IdempotencyKey.id == record_id,
            IdempotencyKey.status == "in_progress",
        )
        .values(
            status="completed",
            response_status_code=status_code,
            response_body=response_body,
            resource_id=resource_id,
            updated_at=datetime.now(timezone.utc),
        )
        .returning(IdempotencyKey.id)
    )
    return result.scalar_one_or_none() is not None


async def release_idempotency_key_in_session(
    db: AsyncSession,
    record_id: UUID,
) -> None:
    await db.execute(
        delete(IdempotencyKey).where(
            IdempotencyKey.id == record_id,
            IdempotencyKey.status == "in_progress",
        )
    )


async def cleanup_expired_idempotency_keys(
    db: AsyncSession,
    *,
    now: datetime | None = None,
    batch_size: int = 500,
) -> int:
    current = now or datetime.now(timezone.utc)
    ids_result = await db.execute(
        select(IdempotencyKey.id)
        .where(IdempotencyKey.expires_at <= current)
        .order_by(IdempotencyKey.expires_at.asc())
        .limit(batch_size)
        .with_for_update(skip_locked=True)
    )
    ids = list(ids_result.scalars().all())
    if not ids:
        return 0
    result = await db.execute(
        delete(IdempotencyKey).where(
            IdempotencyKey.id.in_(ids),
            IdempotencyKey.expires_at <= current,
        )
    )
    return result.rowcount or 0


async def claim_idempotency_key(
    *,
    user_id: UUID,
    scope: str,
    key_hash: str,
    request_hash: str,
    locked_until: datetime,
    expires_at: datetime,
) -> ClaimResult:
    async with AsyncSessionLocal() as db:
        claim = await claim_idempotency_key_in_session(
            db,
            user_id=user_id,
            scope=scope,
            key_hash=key_hash,
            request_hash=request_hash,
            locked_until=locked_until,
            expires_at=expires_at,
        )
        await db.commit()
        return claim


async def complete_idempotency_key(
    record_id: UUID,
    *,
    status_code: int,
    response_body: Any | None,
    resource_id: UUID | None = None,
) -> bool:
    async with AsyncSessionLocal() as db:
        completed = await complete_idempotency_key_in_session(
            db,
            record_id,
            status_code=status_code,
            response_body=response_body,
            resource_id=resource_id,
        )
        if not completed:
            await db.rollback()
            return False
        await db.commit()
        return True


async def release_idempotency_key(record_id: UUID) -> None:
    async with AsyncSessionLocal() as db:
        await release_idempotency_key_in_session(db, record_id)
        await db.commit()
