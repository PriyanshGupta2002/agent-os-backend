from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.integrations.router import router


@pytest.fixture
def test_app():
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")

    user = Mock()
    user.id = uuid4()

    db = object()

    async def override_get_db():
        yield db

    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_db] = override_get_db

    app.state.test_user = user
    app.state.test_db = db
    app.state.redis = object()

    return app


@pytest.fixture
async def client(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_get_integrations_success(
    client,
    test_app,
    monkeypatch,
):
    integration = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="connected",
        last_connected_at=datetime.now(timezone.utc),
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    mock_service = AsyncMock(return_value=[integration])

    monkeypatch.setattr(
        "modules.integrations.router.list_user_integrations",
        mock_service,
    )

    response = await client.get("/api/v1/integrations")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["provider"] == "github"
    assert response.json()[0]["name"] == "GitHub"

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
    )


@pytest.mark.asyncio
async def test_get_integrations_empty(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "modules.integrations.router.list_user_integrations",
        AsyncMock(return_value=[]),
    )

    response = await client.get("/api/v1/integrations")

    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.asyncio
async def test_get_integrations_does_not_expose_credentials(
    client,
    monkeypatch,
):
    integration = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="connected",
        last_connected_at=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        credentials_encrypted="secret",
        access_token="secret-token",
    )

    monkeypatch.setattr(
        "modules.integrations.router.list_user_integrations",
        AsyncMock(return_value=[integration]),
    )

    response = await client.get("/api/v1/integrations")

    assert response.status_code == 200

    result = response.json()[0]

    assert "credentials_encrypted" not in result
    assert "access_token" not in result


@pytest.mark.asyncio
async def test_get_integrations_exposes_reauthorization_status_and_github_identity(
    client,
    monkeypatch,
):
    integration = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="reauthorization_required",
        last_connected_at=None,
        provider_account_login="octocat",
        provider_avatar_url=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    monkeypatch.setattr(
        "modules.integrations.router.list_user_integrations",
        AsyncMock(return_value=[integration]),
    )

    response = await client.get("/api/v1/integrations")

    assert response.status_code == 200
    assert response.json()[0]["status"] == "reauthorization_required"
    assert response.json()[0]["provider_account_login"] == "octocat"


@pytest.mark.asyncio
async def test_reconnect_github_starts_oauth_for_owned_integration(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()
    attempt_id = uuid4()
    prepare_reconnect = AsyncMock(return_value=SimpleNamespace(id=integration_id))
    create_attempt = AsyncMock(return_value=attempt_id)
    complete_oauth = AsyncMock()
    monkeypatch.setattr(
        "modules.integrations.router.prepare_github_reconnect",
        prepare_reconnect,
    )
    monkeypatch.setattr(
        "modules.integrations.router.create_mcp_oauth_attempt",
        create_attempt,
    )
    monkeypatch.setattr(
        "modules.integrations.router.complete_github_mcp_oauth",
        complete_oauth,
    )

    response = await client.post(
        f"/api/v1/integrations/{integration_id}/github/reconnect"
    )

    assert response.status_code == 202
    assert response.json() == {
        "integration_id": str(integration_id),
        "attempt_id": str(attempt_id),
        "status": "pending",
    }
    prepare_reconnect.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        integration_id=integration_id,
        redis=test_app.state.redis,
    )
    complete_oauth.assert_awaited_once_with(
        user_id=test_app.state.test_user.id,
        integration_id=integration_id,
        attempt_id=attempt_id,
        redis=test_app.state.redis,
    )


@pytest.mark.asyncio
async def test_create_integration_success(client, test_app, monkeypatch):
    integration = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="connected",
        last_connected_at=datetime.now(timezone.utc),
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    mock_service = AsyncMock(return_value=integration)

    monkeypatch.setattr(
        "modules.integrations.router.create_user_integration",
        mock_service,
    )

    payload = {
        "provider": "github",
        "name": "GitHub",
        "server_url": "https://example.com/mcp",
        "auth_type": "bearer",
        "access_token": "test-token",
    }

    response = await client.post(
        "/api/v1/integrations",
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["provider"] == "github"
    assert response.json()["name"] == "GitHub"

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        data=payload,
        redis=test_app.state.redis,
    )


@pytest.mark.asyncio
async def test_create_integration_rejects_bearer_without_token(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "modules.integrations.router.create_user_integration",
        AsyncMock(side_effect=ValueError("Access token is required")),
    )

    payload = {
        "provider": "github",
        "name": "GitHub",
        "server_url": "https://example.com/mcp",
        "auth_type": "bearer",
    }

    response = await client.post(
        "/api/v1/integrations",
        json=payload,
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_create_integration_rejects_token_with_none_auth(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        "modules.integrations.router.create_user_integration",
        AsyncMock(
            side_effect=ValueError(
                "Access token is not allowed with none authentication"
            )
        ),
    )

    payload = {
        "provider": "github",
        "name": "GitHub",
        "server_url": "https://example.com/mcp",
        "auth_type": "none",
        "access_token": "test-token",
    }

    response = await client.post(
        "/api/v1/integrations",
        json=payload,
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_get_integration_success(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()

    integration = SimpleNamespace(
        id=integration_id,
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="connected",
        last_connected_at=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    mock_service = AsyncMock(return_value=integration)

    monkeypatch.setattr(
        "modules.integrations.router.get_user_integration_details",
        mock_service,
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}")

    assert response.status_code == 200
    assert response.json()["id"] == str(integration_id)
    assert response.json()["provider"] == "github"

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        connection_id=integration_id,
    )


@pytest.mark.asyncio
async def test_get_integration_not_found(client, monkeypatch):
    integration_id = uuid4()

    monkeypatch.setattr(
        "modules.integrations.router.get_user_integration_details",
        AsyncMock(side_effect=ValueError("Integration not found")),
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_integration_rejects_other_users_connection(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()

    mock_service = AsyncMock(side_effect=ValueError("Integration not found"))

    monkeypatch.setattr(
        "modules.integrations.router.get_user_integration_details",
        mock_service,
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}")

    assert response.status_code == 404

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        connection_id=integration_id,
    )


@pytest.mark.asyncio
async def test_get_integration_tools_success(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()

    mock_service = AsyncMock(
        return_value=[
            SimpleNamespace(
                name="create_issue",
                description="Create a GitHub issue",
                input_schema={"type": "object", "properties": {}},
            )
        ]
    )

    monkeypatch.setattr(
        "modules.integrations.router.discover_user_integration_tools",
        mock_service,
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}/tools")

    assert response.status_code == 200

    result = response.json()

    assert result["integration_id"] == str(integration_id)
    assert len(result["tools"]) == 1
    assert result["tools"][0]["name"] == "create_issue"

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        connection_id=integration_id,
        redis=test_app.state.redis,
    )


@pytest.mark.asyncio
async def test_get_integration_tools_not_found(client, monkeypatch):
    integration_id = uuid4()

    monkeypatch.setattr(
        "modules.integrations.router.discover_user_integration_tools",
        AsyncMock(side_effect=ValueError("Integration not found")),
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}/tools")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_integration_tools_reject_other_users_connection(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()

    mock_service = AsyncMock(side_effect=ValueError("Integration not found"))

    monkeypatch.setattr(
        "modules.integrations.router.discover_user_integration_tools",
        mock_service,
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}/tools")

    assert response.status_code == 404

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        connection_id=integration_id,
        redis=test_app.state.redis,
    )


@pytest.mark.asyncio
async def test_delete_integration_success(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()

    mock_service = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "modules.integrations.router.delete_user_integration",
        mock_service,
    )

    response = await client.delete(f"/api/v1/integrations/{integration_id}")

    assert response.status_code == 204
    assert response.content == b""

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        connection_id=integration_id,
        redis=test_app.state.redis,
    )


@pytest.mark.asyncio
async def test_delete_integration_not_found(client, monkeypatch):
    integration_id = uuid4()

    monkeypatch.setattr(
        "modules.integrations.router.delete_user_integration",
        AsyncMock(side_effect=ValueError("Integration not found")),
    )

    response = await client.delete(f"/api/v1/integrations/{integration_id}")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_delete_integration_rejects_other_users_connection(
    client,
    test_app,
    monkeypatch,
):
    integration_id = uuid4()

    mock_service = AsyncMock(side_effect=ValueError("Integration not found"))

    monkeypatch.setattr(
        "modules.integrations.router.delete_user_integration",
        mock_service,
    )

    response = await client.delete(f"/api/v1/integrations/{integration_id}")

    assert response.status_code == 404

    mock_service.assert_awaited_once_with(
        db=test_app.state.test_db,
        user_id=test_app.state.test_user.id,
        connection_id=integration_id,
        redis=test_app.state.redis,
    )


@pytest.mark.asyncio
async def test_create_integration_does_not_expose_credentials(
    client,
    monkeypatch,
):
    integration = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="connected",
        last_connected_at=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        credentials_encrypted="encrypted-secret",
        access_token="secret-token",
    )

    monkeypatch.setattr(
        "modules.integrations.router.create_user_integration",
        AsyncMock(return_value=integration),
    )

    response = await client.post(
        "/api/v1/integrations",
        json={
            "provider": "github",
            "name": "GitHub",
            "server_url": "https://example.com/mcp",
            "auth_type": "bearer",
            "access_token": "secret-token",
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert "credentials_encrypted" not in result
    assert "access_token" not in result


@pytest.mark.asyncio
async def test_get_integration_does_not_expose_credentials(
    client,
    monkeypatch,
):
    integration = SimpleNamespace(
        id=uuid4(),
        provider="github",
        name="GitHub",
        server_url="https://example.com/mcp",
        auth_type="bearer",
        status="connected",
        last_connected_at=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        credentials_encrypted="encrypted-secret",
        access_token="secret-token",
    )

    monkeypatch.setattr(
        "modules.integrations.router.get_user_integration_details",
        AsyncMock(return_value=integration),
    )

    response = await client.get(f"/api/v1/integrations/{integration.id}")

    assert response.status_code == 200

    result = response.json()

    assert "credentials_encrypted" not in result
    assert "access_token" not in result


@pytest.mark.asyncio
async def test_get_integration_tools_does_not_expose_credentials(
    client,
    monkeypatch,
):
    integration_id = uuid4()

    monkeypatch.setattr(
        "modules.integrations.router.discover_user_integration_tools",
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    name="create_issue",
                    description="Create issue",
                    input_schema={"type": "object"},
                    access_token="secret-token",
                    credentials_encrypted="encrypted-secret",
                )
            ]
        ),
    )

    response = await client.get(f"/api/v1/integrations/{integration_id}/tools")

    assert response.status_code == 200

    result = response.json()

    assert "access_token" not in response.text
    assert "credentials_encrypted" not in response.text
