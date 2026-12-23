from types import SimpleNamespace
from uuid import uuid4

from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
import pytest
from redis.exceptions import RedisError

from core.config import settings
from core.rate_limit import build_rate_limit_key, check_rate_limit
from modules.authentication.dependencies import get_current_user
from modules.authentication.rate_limit import rate_limit_by_ip, rate_limit_by_user


class FakeRateLimitRedis:
    def __init__(self):
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}
        self.eval_calls: list[tuple[str, int]] = []

    async def eval(self, script: str, numkeys: int, key: str, ttl: int):
        self.eval_calls.append((key, int(ttl)))
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        if count == 1:
            self.ttls[key] = int(ttl)
        return [count, self.ttls[key]]


class FailingRateLimitRedis:
    async def eval(self, *args, **kwargs):
        raise RedisError("redis unavailable")


def build_app(redis_client, *, by_user: bool = False, limit: int = 2, key: str | None = None):
    app = FastAPI()
    if redis_client is not None:
        app.state.redis = redis_client

    if by_user:
        bucket = key or "test.user"

        @app.get("/limited")
        async def limited(
            _rate_limit: None = Depends(
                rate_limit_by_user(bucket, limit=limit, window_seconds=60)
            ),
        ):
            return {"ok": True}

        user = SimpleNamespace(id=uuid4())

        async def fake_current_user():
            return user

        app.dependency_overrides[get_current_user] = fake_current_user
        app.state.test_user = user
    else:
        bucket = key or "test.ip"

        @app.get("/limited")
        async def limited(
            _rate_limit: None = Depends(
                rate_limit_by_ip(bucket, limit=limit, window_seconds=60)
            ),
        ):
            return {"ok": True}

    return app


@pytest.mark.asyncio
async def test_check_rate_limit_allows_then_blocks_with_retry_after():
    redis_client = FakeRateLimitRedis()

    first = await check_rate_limit(
        redis_client,
        bucket="login",
        identifier="1.2.3.4",
        limit=2,
        window_seconds=60,
        now=120,
    )
    second = await check_rate_limit(
        redis_client,
        bucket="login",
        identifier="1.2.3.4",
        limit=2,
        window_seconds=60,
        now=121,
    )
    third = await check_rate_limit(
        redis_client,
        bucket="login",
        identifier="1.2.3.4",
        limit=2,
        window_seconds=60,
        now=122,
    )

    assert first.allowed is True
    assert first.remaining == 1
    assert second.allowed is True
    assert second.remaining == 0
    assert third.allowed is False
    assert third.retry_after == 60

    expected_key, _ = build_rate_limit_key("login", "1.2.3.4", 60, now=120)
    assert redis_client.eval_calls[0][0] == expected_key
    assert expected_key == "agentos:ratelimit:login:1.2.3.4:120"


@pytest.mark.asyncio
async def test_rate_limit_by_ip_returns_429_with_headers():
    app = build_app(FakeRateLimitRedis(), limit=2)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        first = await client.get("/limited")
        second = await client.get("/limited")
        third = await client.get("/limited")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.json()["detail"] == "Rate limit exceeded"
    retry_after = int(third.headers["Retry-After"])
    assert 1 <= retry_after <= 60
    assert third.headers["X-RateLimit-Limit"] == "2"
    assert third.headers["X-RateLimit-Remaining"] == "0"


@pytest.mark.asyncio
async def test_rate_limit_by_user_scopes_bucket_to_user_id():
    redis_client = FakeRateLimitRedis()
    app = build_app(redis_client, by_user=True, limit=1, key="runs.start")
    user_id = app.state.test_user.id

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        first = await client.get("/limited")
        second = await client.get("/limited")

    assert first.status_code == 200
    assert second.status_code == 429
    assert str(user_id) in redis_client.eval_calls[0][0]


@pytest.mark.asyncio
async def test_rate_limit_skips_when_redis_is_missing_or_unusable():
    for redis_client in (None, object()):
        app = build_app(redis_client, limit=1)
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            first = await client.get("/limited")
            second = await client.get("/limited")

        assert first.status_code == 200
        assert second.status_code == 200


@pytest.mark.asyncio
async def test_rate_limit_fails_open_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_fail_open", True)
    app = build_app(FailingRateLimitRedis(), limit=1)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/limited")

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_rate_limit_fails_closed_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_fail_open", False)
    app = build_app(FailingRateLimitRedis(), limit=1)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/limited")

    assert response.status_code == 503
    assert response.json()["detail"] == "Rate limiter unavailable"


@pytest.mark.asyncio
async def test_rate_limit_can_be_disabled(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_enabled", False)
    redis_client = FakeRateLimitRedis()
    app = build_app(redis_client, limit=1)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        first = await client.get("/limited")
        second = await client.get("/limited")

    assert first.status_code == 200
    assert second.status_code == 200
    assert redis_client.eval_calls == []
