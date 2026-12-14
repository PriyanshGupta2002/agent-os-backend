from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from mcp.shared.auth import OAuthToken

from modules.integrations import oauth_storage


class FakeAsyncSession:
    def __init__(self):
        self.commit = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None


@pytest.mark.asyncio
async def test_rotated_tokens_and_expiries_are_persisted_in_one_commit(monkeypatch):
    connection = SimpleNamespace(
        refresh_token_encrypted="encrypted:old-refresh-token",
        refresh_token_expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        credentials_encrypted="encrypted:old-access-token",
        access_token_expires_at=None,
        scopes="read:user",
    )
    db = FakeAsyncSession()
    storage = oauth_storage.DatabaseOAuthTokenStorage(uuid4(), uuid4())

    monkeypatch.setattr(oauth_storage, "AsyncSessionLocal", lambda: db)
    monkeypatch.setattr(
        storage,
        "_get_connection",
        AsyncMock(return_value=connection),
    )
    monkeypatch.setattr(
        oauth_storage,
        "encrypt_credentials",
        lambda value: f"encrypted:{value}",
    )
    monkeypatch.setattr(
        oauth_storage,
        "decrypt_credentials",
        lambda value: value.removeprefix("encrypted:"),
    )

    storage.set_pending_refresh_token_expiry(7200)
    before_write = datetime.now(timezone.utc)
    await storage.set_tokens(
        OAuthToken(
            access_token="new-access-token",
            refresh_token="rotated-refresh-token",
            expires_in=3600,
            token_type="Bearer",
            scope="read:user",
        )
    )
    after_write = datetime.now(timezone.utc)

    assert connection.credentials_encrypted == "encrypted:new-access-token"
    assert connection.refresh_token_encrypted == "encrypted:rotated-refresh-token"
    assert before_write + timedelta(seconds=3599) <= connection.access_token_expires_at
    assert connection.access_token_expires_at <= after_write + timedelta(seconds=3601)
    assert before_write + timedelta(seconds=7199) <= connection.refresh_token_expires_at
    assert connection.refresh_token_expires_at <= after_write + timedelta(seconds=7201)
    db.commit.assert_awaited_once()

    persisted_tokens = await storage.get_tokens()
    assert persisted_tokens is not None
    assert persisted_tokens.access_token == "new-access-token"
    assert persisted_tokens.refresh_token == "rotated-refresh-token"


@pytest.mark.asyncio
async def test_expired_refresh_token_marks_integration_for_reauthorization(monkeypatch):
    connection = SimpleNamespace(
        credentials_encrypted="encrypted:access-token",
        refresh_token_encrypted="encrypted:expired-refresh-token",
        refresh_token_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        access_token_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        scopes="read:user",
        status="connected",
    )
    db = FakeAsyncSession()
    storage = oauth_storage.DatabaseOAuthTokenStorage(uuid4(), uuid4())

    monkeypatch.setattr(oauth_storage, "AsyncSessionLocal", lambda: db)
    monkeypatch.setattr(
        storage,
        "_get_connection",
        AsyncMock(return_value=connection),
    )
    monkeypatch.setattr(
        oauth_storage,
        "decrypt_credentials",
        lambda value: value.removeprefix("encrypted:"),
    )

    tokens = await storage.get_tokens()

    assert tokens is not None
    assert tokens.access_token == "access-token"
    assert tokens.refresh_token is None
    assert connection.status == "reauthorization_required"
    db.commit.assert_awaited_once()

