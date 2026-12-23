from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from modules.idempotency.store import (
    IdempotencyRecord,
    claim_idempotency_key,
    claim_idempotency_key_in_session,
    complete_idempotency_key,
    complete_idempotency_key_in_session,
    release_idempotency_key,
    release_idempotency_key_in_session,
)

MAX_IDEMPOTENCY_KEY_CHARS = 255


class IdempotencyError(Exception):
    pass


class IdempotencyKeyInvalidError(IdempotencyError, ValueError):
    pass


class IdempotencyConflictError(IdempotencyError):
    pass


class IdempotencyInProgressError(IdempotencyError):
    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: int = 1,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, retry_after_seconds)


@dataclass(frozen=True)
class IdempotencyHandle:
    active: bool
    record_id: UUID | None = None
    replay: IdempotencyRecord | None = None


def _normalize_key(key: str) -> str:
    if not isinstance(key, str):
        raise IdempotencyKeyInvalidError("Idempotency-Key must be a string")
    cleaned = key.strip()
    if not cleaned:
        raise IdempotencyKeyInvalidError("Idempotency-Key must not be empty")
    if len(cleaned) > MAX_IDEMPOTENCY_KEY_CHARS:
        raise IdempotencyKeyInvalidError(
            f"Idempotency-Key must be at most {MAX_IDEMPOTENCY_KEY_CHARS} characters"
        )
    return cleaned


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_request_payload(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return _hash_text(canonical)


async def begin_idempotent_request(
    *,
    user_id: UUID,
    scope: str,
    key: str,
    request_payload: Any,
    db: AsyncSession | None = None,
) -> IdempotencyHandle:
    normalized_key = _normalize_key(key)
    now = datetime.now(timezone.utc)
    claim_args = {
        "user_id": user_id,
        "scope": scope,
        "key_hash": _hash_text(normalized_key),
        "request_hash": _hash_request_payload(request_payload),
        "locked_until": now
        + timedelta(seconds=settings.idempotency_lock_seconds),
        "expires_at": now + timedelta(hours=settings.idempotency_ttl_hours),
    }
    if db is None:
        claim = await claim_idempotency_key(**claim_args)
    else:
        claim = await claim_idempotency_key_in_session(db, **claim_args)

    if claim.conflict:
        raise IdempotencyConflictError(
            "Idempotency-Key was already used with a different request"
        )
    if claim.in_progress:
        raise IdempotencyInProgressError(
            "A request with this Idempotency-Key is already in progress",
            retry_after_seconds=claim.retry_after_seconds or 1,
        )
    if claim.replay is not None:
        return IdempotencyHandle(active=False, replay=claim.replay)
    if not claim.claimed or claim.record_id is None:
        raise RuntimeError("Idempotency key claim returned no result")

    return IdempotencyHandle(active=True, record_id=claim.record_id)


async def complete_idempotent_request(
    handle: IdempotencyHandle,
    *,
    status_code: int,
    response_body: Any | None,
    resource_id: UUID | None = None,
    db: AsyncSession | None = None,
) -> bool:
    if not handle.active or handle.record_id is None:
        return False
    if db is None:
        return await complete_idempotency_key(
            handle.record_id,
            status_code=status_code,
            response_body=response_body,
            resource_id=resource_id,
        )
    return await complete_idempotency_key_in_session(
        db,
        handle.record_id,
        status_code=status_code,
        response_body=response_body,
        resource_id=resource_id,
    )


async def abandon_idempotent_request(
    handle: IdempotencyHandle,
    *,
    db: AsyncSession | None = None,
) -> None:
    if not handle.active or handle.record_id is None:
        return
    if db is None:
        await release_idempotency_key(handle.record_id)
        return
    await release_idempotency_key_in_session(db, handle.record_id)
