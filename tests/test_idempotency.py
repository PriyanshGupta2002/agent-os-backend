from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel
import pytest
import pytest_asyncio
from sqlalchemy import select

from modules.authentication.models import User
from modules.idempotency.http import execute_idempotent_request
from modules.idempotency.models import IdempotencyKey
from modules.idempotency.service import (
    IdempotencyConflictError,
    IdempotencyInProgressError,
    IdempotencyKeyInvalidError,
    abandon_idempotent_request,
    begin_idempotent_request,
    complete_idempotent_request,
)


@pytest_asyncio.fixture
async def idempotent_db(monkeypatch, test_session_factory):
    monkeypatch.setattr(
        "modules.idempotency.store.AsyncSessionLocal",
        test_session_factory,
    )
    return test_session_factory


@pytest_asyncio.fixture
async def idempotency_user(test_session_factory):
    async with test_session_factory() as db:
        user = User(
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        return user.id


async def _create_user(test_session_factory) -> UUID:
    async with test_session_factory() as db:
        user = User(
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        return user.id


@pytest.mark.asyncio
async def test_completed_request_replays_without_rebooking(
    idempotent_db,
    idempotency_user,
):
    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-1",
        request_payload={"name": "alpha"},
    )
    assert handle.active is True
    assert handle.record_id is not None

    assert (
        await complete_idempotent_request(
            handle,
            status_code=201,
            response_body={"id": "resource-1"},
        )
        is True
    )

    replay = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-1",
        request_payload={"name": "alpha"},
    )
    assert replay.active is False
    assert replay.replay is not None
    assert replay.replay.response_status_code == 201
    assert replay.replay.response_body == {"id": "resource-1"}


@pytest.mark.asyncio
async def test_same_key_with_different_payload_conflicts(
    idempotent_db,
    idempotency_user,
):
    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-2",
        request_payload={"name": "alpha"},
    )
    await complete_idempotent_request(
        handle,
        status_code=200,
        response_body={"ok": True},
    )

    with pytest.raises(IdempotencyConflictError):
        await begin_idempotent_request(
            user_id=idempotency_user,
            scope="test.create",
            key="key-2",
            request_payload={"name": "beta"},
        )


@pytest.mark.asyncio
async def test_in_progress_key_returns_in_progress_error(
    idempotent_db,
    idempotency_user,
):
    await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-3",
        request_payload={"name": "alpha"},
    )

    with pytest.raises(IdempotencyInProgressError):
        await begin_idempotent_request(
            user_id=idempotency_user,
            scope="test.create",
            key="key-3",
            request_payload={"name": "alpha"},
        )


@pytest.mark.asyncio
async def test_abandoned_key_can_be_reclaimed(
    idempotent_db,
    idempotency_user,
):
    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-4",
        request_payload={"name": "alpha"},
    )
    await abandon_idempotent_request(handle)

    retry = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-4",
        request_payload={"name": "alpha"},
    )
    assert retry.active is True
    assert retry.record_id is not None


@pytest.mark.asyncio
async def test_expired_lock_can_be_taken_over(
    idempotent_db,
    idempotency_user,
):
    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-5",
        request_payload={"name": "alpha"},
    )

    async with idempotent_db() as db:
        result = await db.execute(
            select(IdempotencyKey).where(
                IdempotencyKey.id == handle.record_id
            )
        )
        row = result.scalar_one()
        row.locked_until = datetime.now(timezone.utc) - timedelta(seconds=1)
        await db.commit()

    takeover = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-5",
        request_payload={"name": "alpha"},
    )
    assert takeover.active is True
    assert takeover.record_id == handle.record_id


@pytest.mark.asyncio
async def test_expired_completed_key_is_reused_for_new_request(
    idempotent_db,
    idempotency_user,
):
    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-6",
        request_payload={"name": "alpha"},
    )
    await complete_idempotent_request(
        handle,
        status_code=200,
        response_body={"ok": True},
    )

    async with idempotent_db() as db:
        result = await db.execute(
            select(IdempotencyKey).where(
                IdempotencyKey.id == handle.record_id
            )
        )
        row = result.scalar_one()
        row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await db.commit()

    fresh = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="key-6",
        request_payload={"name": "beta"},
    )
    assert fresh.active is True
    assert fresh.record_id != handle.record_id


@pytest.mark.asyncio
async def test_idempotency_keys_are_scoped_by_user_and_scope(
    idempotent_db,
    idempotency_user,
    test_session_factory,
):
    second_user = await _create_user(test_session_factory)

    first = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.create",
        key="shared-key",
        request_payload={"name": "alpha"},
    )
    same_user_other_scope = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.delete",
        key="shared-key",
        request_payload={"name": "alpha"},
    )
    other_user = await begin_idempotent_request(
        user_id=second_user,
        scope="test.create",
        key="shared-key",
        request_payload={"name": "alpha"},
    )

    assert first.active is True
    assert same_user_other_scope.active is True
    assert other_user.active is True


@pytest.mark.asyncio
async def test_invalid_idempotency_keys_are_rejected(idempotency_user):
    for key in ("", "   ", "x" * 256):
        with pytest.raises(IdempotencyKeyInvalidError):
            await begin_idempotent_request(
                user_id=idempotency_user,
                scope="test.create",
                key=key,
                request_payload={"name": "alpha"},
            )


class ItemResponse(BaseModel):
    id: UUID
    value: str


@pytest_asyncio.fixture
async def idempotent_http_client(idempotent_db, idempotency_user):
    app = FastAPI()
    state = {"calls": 0, "fail_next": False}

    @app.post("/items", status_code=201, response_model=ItemResponse)
    async def create_item(request: Request, payload: dict):
        async def execute():
            state["calls"] += 1
            if state["fail_next"]:
                state["fail_next"] = False
                raise RuntimeError("boom")
            return ItemResponse(
                id=UUID(payload["id"]),
                value=payload["value"],
            )

        return await execute_idempotent_request(
            request=request,
            user_id=idempotency_user,
            scope="test.items.create",
            request_payload=payload,
            status_code=201,
            execute=execute,
            resource_id_resolver=lambda response: response.id,
        )

    @app.delete("/items/{item_id}", status_code=204)
    async def delete_item(item_id: UUID, request: Request):
        async def execute():
            state["calls"] += 1

        return await execute_idempotent_request(
            request=request,
            user_id=idempotency_user,
            scope="test.items.delete",
            request_payload={"item_id": str(item_id)},
            status_code=204,
            execute=execute,
            resource_id_resolver=lambda _: item_id,
        )

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client, state


@pytest.mark.asyncio
async def test_http_request_with_idempotency_key_replays_response(
    idempotent_http_client,
):
    client, state = idempotent_http_client
    item_id = str(uuid4())
    payload = {"id": item_id, "value": "alpha"}

    first = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "http-key-1"},
    )
    second = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "http-key-1"},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json() == first.json()
    assert state["calls"] == 1


@pytest.mark.asyncio
async def test_http_request_rejects_reused_key_with_different_payload(
    idempotent_http_client,
):
    client, state = idempotent_http_client
    first_payload = {"id": str(uuid4()), "value": "alpha"}
    second_payload = {"id": str(uuid4()), "value": "beta"}

    first = await client.post(
        "/items",
        json=first_payload,
        headers={"Idempotency-Key": "http-key-2"},
    )
    conflict = await client.post(
        "/items",
        json=second_payload,
        headers={"Idempotency-Key": "http-key-2"},
    )

    assert first.status_code == 201
    assert conflict.status_code == 409
    assert "different request" in conflict.json()["detail"]
    assert state["calls"] == 1


@pytest.mark.asyncio
async def test_http_in_progress_returns_retry_after_header(
    idempotent_http_client, idempotency_user
):
    client, state = idempotent_http_client
    payload = {"id": str(uuid4()), "value": "alpha"}

    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.items.create",
        key="http-key-in-progress",
        request_payload=payload,
    )
    assert handle.active is True

    response = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "http-key-in-progress"},
    )

    assert response.status_code == 409
    assert int(response.headers["retry-after"]) >= 1
    assert state["calls"] == 0


@pytest.mark.asyncio
async def test_http_request_without_key_executes_normally(
    idempotent_http_client,
):
    client, state = idempotent_http_client
    payload = {"id": str(uuid4()), "value": "alpha"}

    first = await client.post("/items", json=payload)
    second = await client.post("/items", json=payload)

    assert first.status_code == 201
    assert second.status_code == 201
    assert state["calls"] == 2


@pytest.mark.asyncio
async def test_http_204_response_replays_empty_body(
    idempotent_http_client,
):
    client, state = idempotent_http_client
    item_id = uuid4()

    first = await client.delete(
        f"/items/{item_id}",
        headers={"Idempotency-Key": "delete-key-1"},
    )
    second = await client.delete(
        f"/items/{item_id}",
        headers={"Idempotency-Key": "delete-key-1"},
    )

    assert first.status_code == 204
    assert first.content == b""
    assert second.status_code == 204
    assert second.content == b""
    assert state["calls"] == 1


@pytest.mark.asyncio
async def test_http_failed_request_releases_key_for_retry(
    idempotent_http_client,
):
    client, state = idempotent_http_client
    payload = {"id": str(uuid4()), "value": "alpha"}
    state["fail_next"] = True

    failed = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "http-key-3"},
    )
    retried = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "http-key-3"},
    )
    replayed = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "http-key-3"},
    )

    assert failed.status_code == 500
    assert retried.status_code == 201
    assert replayed.status_code == 201
    assert replayed.json() == retried.json()
    assert state["calls"] == 2


@pytest.mark.asyncio
async def test_http_rejects_overlong_idempotency_key(
    idempotent_http_client,
):
    client, state = idempotent_http_client
    payload = {"id": str(uuid4()), "value": "alpha"}

    response = await client.post(
        "/items",
        json=payload,
        headers={"Idempotency-Key": "x" * 256},
    )

    assert response.status_code == 400
    assert state["calls"] == 0


@pytest.mark.asyncio
async def test_transaction_coupled_concurrent_request_waits_and_replays(
    test_engine,
    monkeypatch,
):
    import asyncio
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    from sqlalchemy import delete

    monkeypatch.setattr(
        "modules.idempotency.store.settings.idempotency_wait_timeout_seconds",
        1.0,
    )
    sessions = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    user_id = uuid4()
    async with sessions() as db:
        user = User(
            id=user_id,
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.commit()
    try:
        first_db = sessions()
        second_db = sessions()
        try:
            first = await begin_idempotent_request(
                user_id=user_id,
                scope="test.concurrent",
                key="same-key",
                request_payload={"value": "alpha"},
                db=first_db,
            )
            started = asyncio.Event()

            async def second_request():
                started.set()
                return await begin_idempotent_request(
                    user_id=user_id,
                    scope="test.concurrent",
                    key="same-key",
                    request_payload={"value": "alpha"},
                    db=second_db,
                )

            task = asyncio.create_task(second_request())
            await started.wait()
            await asyncio.sleep(0.1)
            assert not task.done()
            await complete_idempotent_request(
                first,
                status_code=201,
                response_body={"id": "one"},
                db=first_db,
            )
            await first_db.commit()
            second = await task
            assert second.active is False
            assert second.replay is not None
            assert second.replay.response_status_code == 201
            assert second.replay.response_body == {"id": "one"}
            await second_db.rollback()
        finally:
            await first_db.close()
            await second_db.close()
    finally:
        async with sessions() as db:
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()


@pytest.mark.asyncio
async def test_transaction_coupled_concurrent_wait_timeout_returns_in_progress(
    test_engine,
    monkeypatch,
):
    import asyncio
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    from sqlalchemy import delete

    monkeypatch.setattr(
        "modules.idempotency.store.settings.idempotency_wait_timeout_seconds",
        0.2,
    )
    sessions = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    user_id = uuid4()
    async with sessions() as db:
        user = User(
            id=user_id,
            email=f"{uuid4()}@test.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.commit()
    try:
        first_db = sessions()
        second_db = sessions()
        try:
            handle = await begin_idempotent_request(
                user_id=user_id,
                scope="test.concurrent.timeout",
                key="same-key",
                request_payload={"value": "alpha"},
                db=first_db,
            )
            assert handle.active is True
            with pytest.raises(IdempotencyInProgressError) as exc_info:
                await begin_idempotent_request(
                    user_id=user_id,
                    scope="test.concurrent.timeout",
                    key="same-key",
                    request_payload={"value": "alpha"},
                    db=second_db,
                )
            assert exc_info.value.retry_after_seconds == 1
            await first_db.rollback()
            await second_db.rollback()
        finally:
            await first_db.close()
            await second_db.close()
    finally:
        async with sessions() as db:
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()


@pytest.mark.asyncio
async def test_cleanup_expired_idempotency_keys(idempotent_db, idempotency_user):
    from modules.idempotency.store import cleanup_expired_idempotency_keys

    handle = await begin_idempotent_request(
        user_id=idempotency_user,
        scope="test.cleanup",
        key="cleanup-key",
        request_payload={"value": "alpha"},
    )
    await complete_idempotent_request(
        handle,
        status_code=200,
        response_body={"ok": True},
    )
    async with idempotent_db() as db:
        row = await db.get(IdempotencyKey, handle.record_id)
        row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await db.commit()
        removed = await cleanup_expired_idempotency_keys(db)
        await db.commit()
    assert removed == 1
    assert await db.get(IdempotencyKey, handle.record_id) is None
