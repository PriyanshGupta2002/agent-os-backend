from unittest.mock import Mock

import pytest

from modules.integrations import oauth_service


@pytest.mark.asyncio
async def test_github_identity_verification_uses_authenticated_user_endpoint(
    monkeypatch,
):
    request = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "id": 42,
                "login": "octocat",
                "avatar_url": "https://example.com/avatar.png",
            }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, *, headers):
            request["url"] = url
            request["headers"] = headers
            return FakeResponse()

    monkeypatch.setattr(oauth_service.httpx, "AsyncClient", Mock(return_value=FakeClient()))

    identity = await oauth_service.get_github_user("access-token")

    assert request["url"] == "https://api.github.com/user"
    assert request["headers"]["Authorization"] == "Bearer access-token"
    assert identity == {
        "github_id": 42,
        "github_login": "octocat",
        "avatar_url": "https://example.com/avatar.png",
    }
