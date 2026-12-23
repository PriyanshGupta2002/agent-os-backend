from collections.abc import Awaitable, Callable
import inspect
import logging
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from modules.idempotency.service import (
    IdempotencyConflictError,
    IdempotencyError,
    IdempotencyInProgressError,
    IdempotencyKeyInvalidError,
    abandon_idempotent_request,
    begin_idempotent_request,
    complete_idempotent_request,
)
from modules.idempotency.store import IdempotencyRecord

logger = logging.getLogger(__name__)


def _idempotency_http_exception(exc: IdempotencyError) -> HTTPException:
    if isinstance(exc, IdempotencyKeyInvalidError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    if isinstance(exc, IdempotencyConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    if isinstance(exc, IdempotencyInProgressError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Idempotency request could not be processed",
    )


def _replay_response(record: IdempotencyRecord) -> Response:
    if record.response_status_code == status.HTTP_204_NO_CONTENT:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return JSONResponse(
        status_code=record.response_status_code or status.HTTP_200_OK,
        content=record.response_body,
    )


async def _safe_abandon(handle) -> None:
    try:
        await abandon_idempotent_request(handle)
    except Exception:
        logger.exception(
            "idempotency.release_failed record_id=%s",
            getattr(handle, "record_id", None),
        )


def _resolve_resource_id(
    resolver: Callable[[Any], Any] | None,
    result: Any,
) -> UUID | None:
    if resolver is None or result is None:
        return None
    try:
        value = resolver(result)
        if value is None or isinstance(value, UUID):
            return value
        return UUID(str(value))
    except (AttributeError, TypeError, ValueError):
        return None


def _format_success_response(status_code: int, encoded: Any) -> Response:
    if status_code == status.HTTP_204_NO_CONTENT:
        return Response(status_code=status_code)
    return JSONResponse(status_code=status_code, content=encoded)


async def _execute_in_transaction(
    *,
    db: AsyncSession,
    key: str | None,
    user_id: UUID,
    scope: str,
    request_payload: Any,
    status_code: int,
    execute: Callable[[], Awaitable[Any]],
    resource_id_resolver: Callable[[Any], Any] | None,
    after_commit: Callable[[Any], Any] | None = None,
) -> Any:
    if key is None or not key.strip():
        try:
            result = await execute()
            await db.commit()
        except BaseException:
            await db.rollback()
            raise
        if after_commit is not None:
            try:
                callback_result = after_commit(result)
                if inspect.isawaitable(callback_result):
                    await callback_result
            except Exception:
                logger.exception("idempotency.after_commit_failed")
        encoded = jsonable_encoder(result, by_alias=True)
        return _format_success_response(status_code, encoded)

    try:
        handle = await begin_idempotent_request(
            user_id=user_id,
            scope=scope,
            key=key,
            request_payload=request_payload,
            db=db,
        )
    except IdempotencyError as exc:
        await db.rollback()
        raise _idempotency_http_exception(exc) from exc
    except BaseException:
        await db.rollback()
        raise

    if handle.replay is not None:
        replay = handle.replay
        await db.rollback()
        return _replay_response(replay)

    try:
        result = await execute()
        encoded = jsonable_encoder(result, by_alias=True)
        resource_id = _resolve_resource_id(resource_id_resolver, result)
        completed = await complete_idempotent_request(
            handle,
            status_code=status_code,
            response_body=encoded,
            resource_id=resource_id,
            db=db,
        )
        if not completed:
            raise RuntimeError(
                "Idempotency request could not be completed atomically"
            )
        await db.commit()
    except BaseException:
        await db.rollback()
        raise

    if after_commit is not None:
        try:
            callback_result = after_commit(result)
            if inspect.isawaitable(callback_result):
                await callback_result
        except Exception:
            logger.exception("idempotency.after_commit_failed")

    return _format_success_response(status_code, encoded)


async def execute_idempotent_request(
    *,
    request: Request,
    user_id: UUID,
    scope: str,
    request_payload: Any,
    status_code: int,
    execute: Callable[[], Awaitable[Any]],
    resource_id_resolver: Callable[[Any], Any] | None = None,
    db: AsyncSession | None = None,
    after_commit: Callable[[Any], Any] | None = None,
) -> Any:
    key = request.headers.get("idempotency-key")
    if db is not None:
        return await _execute_in_transaction(
            db=db,
            key=key,
            user_id=user_id,
            scope=scope,
            request_payload=request_payload,
            status_code=status_code,
            execute=execute,
            resource_id_resolver=resource_id_resolver,
            after_commit=after_commit,
        )

    if key is None or not key.strip():
        return await execute()

    try:
        handle = await begin_idempotent_request(
            user_id=user_id,
            scope=scope,
            key=key,
            request_payload=request_payload,
        )
    except IdempotencyError as exc:
        raise _idempotency_http_exception(exc) from exc

    if handle.replay is not None:
        return _replay_response(handle.replay)

    try:
        result = await execute()
    except BaseException:
        await _safe_abandon(handle)
        raise

    encoded = jsonable_encoder(result, by_alias=True)
    resource_id = _resolve_resource_id(resource_id_resolver, result)

    try:
        await complete_idempotent_request(
            handle,
            status_code=status_code,
            response_body=encoded,
            resource_id=resource_id,
        )
    except Exception:
        logger.exception(
            "idempotency.complete_failed record_id=%s",
            handle.record_id,
        )

    if after_commit is not None:
        try:
            callback_result = after_commit(result)
            if inspect.isawaitable(callback_result):
                await callback_result
        except Exception:
            logger.exception("idempotency.after_commit_failed")

    return _format_success_response(status_code, encoded)
