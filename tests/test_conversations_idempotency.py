import asyncio
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.conversations import router as conversations_module
from modules.conversations.router import router as conversations_router
from modules.idempotency.models import IdempotencyKey


@pytest_asyncio.fixture
async def conversations_client(test_session_factory):
    user = User(
        email=f"{uuid4()}@test.com",
        hashed_password="test-password-hash",
    )
    async with test_session_factory() as db:
        db.add(user)
        await db.commit()
        await db.refresh(user)
        user_id = user.id

    app = FastAPI()
    app.include_router(conversations_router, prefix="/api/v1")

    async def override_get_db():
        async with test_session_factory() as db:
            yield db

    async def override_user():
        return SimpleNamespace(id=user_id)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_user

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        yield client, test_session_factory


async def _conversation_count(test_session_factory) -> int:
    async with test_session_factory() as db:
        return await db.scalar(select(func.count()).select_from(Conversation))


@pytest.mark.asyncio
async def test_create_conversation_replays_with_same_key(conversations_client):
    client, test_session_factory = conversations_client

    first = await client.post(
        "/api/v1/conversations",
        json={"title": "Hello"},
        headers={"Idempotency-Key": "conv-key-1"},
    )
    second = await client.post(
        "/api/v1/conversations",
        json={"title": "Hello"},
        headers={"Idempotency-Key": "conv-key-1"},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json() == first.json()
    assert await _conversation_count(test_session_factory) == 1

    async with test_session_factory() as db:
        record = (
            await db.execute(
                select(IdempotencyKey).where(
                    IdempotencyKey.scope == "conversations.create"
                )
            )
        ).scalar_one()
    assert record.response_status_code == 201


@pytest.mark.asyncio
async def test_create_conversation_rejects_same_key_different_payload(
    conversations_client,
):
    client, test_session_factory = conversations_client

    first = await client.post(
        "/api/v1/conversations",
        json={"title": "Hello"},
        headers={"Idempotency-Key": "conv-key-2"},
    )
    conflict = await client.post(
        "/api/v1/conversations",
        json={"title": "Different"},
        headers={"Idempotency-Key": "conv-key-2"},
    )

    assert first.status_code == 201
    assert conflict.status_code == 409
    assert "different request" in conflict.json()["detail"]
    assert await _conversation_count(test_session_factory) == 1


@pytest.mark.asyncio
async def test_create_conversation_concurrent_duplicate_creates_one(
    test_engine, monkeypatch
):
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    sessions = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    user_id = uuid4()
    async with sessions() as db:
        db.add(
            User(
                id=user_id,
                email=f"{uuid4()}@test.com",
                hashed_password="test-password-hash",
            )
        )
        await db.commit()

    original_create = conversations_module.create_conversation

    async def slow_create(*args, **kwargs):
        result = await original_create(*args, **kwargs)
        await asyncio.sleep(0.2)
        return result

    monkeypatch.setattr(conversations_module, "create_conversation", slow_create)

    app = FastAPI()
    app.include_router(conversations_router, prefix="/api/v1")

    async def override_get_db():
        async with sessions() as db:
            yield db

    async def override_user():
        return SimpleNamespace(id=user_id)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_user

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            first, second = await asyncio.gather(
                client.post(
                    "/api/v1/conversations",
                    json={"title": "Concurrent"},
                    headers={"Idempotency-Key": "conv-key-concurrent"},
                ),
                client.post(
                    "/api/v1/conversations",
                    json={"title": "Concurrent"},
                    headers={"Idempotency-Key": "conv-key-concurrent"},
                ),
            )

        assert first.status_code == 201
        assert second.status_code == 201
        assert first.json() == second.json()

        async with sessions() as db:
            count = await db.scalar(
                select(func.count())
                .select_from(Conversation)
                .where(Conversation.user_id == user_id)
            )
        assert count == 1
    finally:
        async with sessions() as db:
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()


@pytest.mark.asyncio
async def test_create_conversation_failure_rolls_back_and_retry_succeeds(
    conversations_client, monkeypatch
):
    client, test_session_factory = conversations_client

    async def failing_create(db, user_id, data, commit=True):
        db.add(Conversation(user_id=user_id, title=data.title.strip()))
        await db.flush()
        raise RuntimeError("boom after flush")

    with monkeypatch.context() as patch:
        patch.setattr(conversations_module, "create_conversation", failing_create)
        with pytest.raises(RuntimeError, match="boom after flush"):
            await client.post(
                "/api/v1/conversations",
                json={"title": "Boom"},
                headers={"Idempotency-Key": "conv-key-rollback"},
            )

    assert await _conversation_count(test_session_factory) == 0

    async with test_session_factory() as db:
        record_count = await db.scalar(
            select(func.count())
            .select_from(IdempotencyKey)
            .where(IdempotencyKey.scope == "conversations.create")
        )
    assert record_count == 0

    retried = await client.post(
        "/api/v1/conversations",
        json={"title": "Boom"},
        headers={"Idempotency-Key": "conv-key-rollback"},
    )

    assert retried.status_code == 201
    assert await _conversation_count(test_session_factory) == 1


class FakeRateLimitRedis:
    def __init__(self):
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    async def eval(self, script, numkeys, key, ttl):
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        if count == 1:
            self.ttls[key] = int(ttl)
        return [count, self.ttls[key]]


@pytest.mark.asyncio
async def test_create_conversation_rate_limit_returns_429(test_session_factory):
    user = User(
        email=f"{uuid4()}@test.com",
        hashed_password="test-password-hash",
    )
    async with test_session_factory() as db:
        db.add(user)
        await db.commit()
        await db.refresh(user)
        user_id = user.id

    app = FastAPI()
    app.include_router(conversations_router, prefix="/api/v1")
    app.state.redis = FakeRateLimitRedis()

    async def override_get_db():
        async with test_session_factory() as db:
            yield db

    async def override_user():
        return SimpleNamespace(id=user_id)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_user

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        responses = [
            await client.post("/api/v1/conversations", json={"title": "Spam"})
            for _ in range(21)
        ]

    assert [r.status_code for r in responses[:20]] == [201] * 20
    limited = responses[20]
    assert limited.status_code == 429
    assert limited.json()["detail"] == "Rate limit exceeded"
    assert 1 <= int(limited.headers["Retry-After"]) <= 60
    assert limited.headers["X-RateLimit-Limit"] == "20"
    assert limited.headers["X-RateLimit-Remaining"] == "0"


@pytest.mark.asyncio
async def test_create_conversation_without_key_executes_each_time(
    conversations_client,
):
    client, test_session_factory = conversations_client

    first = await client.post("/api/v1/conversations", json={"title": "Hello"})
    second = await client.post("/api/v1/conversations", json={"title": "Hello"})

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] != second.json()["id"]
    assert await _conversation_count(test_session_factory) == 2
