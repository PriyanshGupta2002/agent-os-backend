from uuid import UUID

from sqlalchemy import select, update
from datetime import datetime, timezone
from sqlalchemy.ext.asyncio import AsyncSession

from core.encryption import decrypt_credentials
from modules.integrations.models import IntegrationConnection, IntegrationOAuthState
from modules.integrations.mcp_client import (
    discover_tools,
    discover_github_tools,
    GITHUB_MCP_SERVER_URL,
    create_github_mcp_session,
)
from modules.integrations.tool_factory import convert_mcp_tool
from core.encryption import encrypt_credentials
from db.session import AsyncSessionLocal
from modules.integrations.url_validator import validate_mcp_server_url
from sqlalchemy.exc import IntegrityError


async def get_user_integration(
    db: AsyncSession,
    user_id: UUID,
    connection_id: UUID,
) -> dict:

    result = await db.execute(
        select(IntegrationConnection).where(
            IntegrationConnection.id == connection_id,
            IntegrationConnection.user_id == user_id,
        )
    )

    connection = result.scalar_one_or_none()

    if connection is None:
        raise ValueError("Integration not found")

    if connection.status != "connected":
        raise ValueError("Integration is not connected")

    access_token = None

    if connection.provider != "github" and connection.credentials_encrypted:
        access_token = decrypt_credentials(connection.credentials_encrypted)

    return {
        "id": connection.id,
        "user_id": user_id,
        "provider": connection.provider,
        "name": connection.name,
        "server_url": connection.server_url,
        "auth_type": connection.auth_type,
        "access_token": access_token,
    }


async def discover_user_integration_tools(
    db: AsyncSession,
    user_id: UUID,
    connection_id: UUID,
):
    integration = await get_user_integration(
        db=db,
        user_id=user_id,
        connection_id=connection_id,
    )

    if integration["provider"] == "github":
        return await discover_github_tools(
            user_id=user_id,
            integration_id=integration["id"],
        )

    return await discover_tools(
        server_url=integration["server_url"],
        access_token=integration["access_token"],
    )


async def build_user_integration_tools(
    db: AsyncSession,
    user_id: UUID,
):
    integrations = await get_user_integrations(
        db=db,
        user_id=user_id,
    )

    all_tools = []

    for integration in integrations:
        if integration["provider"] == "github":
            mcp_tools = await discover_github_tools(
                user_id=user_id,
                integration_id=integration["id"],
            )
        else:
            mcp_tools = await discover_tools(
                server_url=integration["server_url"],
                access_token=integration["access_token"],
            )

        connection_id = integration["id"]

        async def resolve_connection(
            connection_id: UUID = connection_id,
        ) -> dict:
            async with AsyncSessionLocal() as fresh_db:
                return await get_user_integration(
                    db=fresh_db,
                    user_id=user_id,
                    connection_id=connection_id,
                )

        for mcp_tool in mcp_tools:
            tool = convert_mcp_tool(
                mcp_tool=mcp_tool,
                resolve_connection=resolve_connection,
                provider=integration["provider"],
            )

            all_tools.append(tool)

    return all_tools


async def get_user_integrations(
    db: AsyncSession,
    user_id: UUID,
) -> list[dict]:

    result = await db.execute(
        select(IntegrationConnection).where(
            IntegrationConnection.user_id == user_id,
            IntegrationConnection.status == "connected",
        )
    )

    connections = result.scalars().all()

    integrations = []

    for connection in connections:
        access_token = None

        if connection.provider != "github" and connection.credentials_encrypted:
            access_token = decrypt_credentials(connection.credentials_encrypted)

        integrations.append(
            {
                "id": connection.id,
                "user_id": user_id,
                "provider": connection.provider,
                "name": connection.name,
                "server_url": connection.server_url,
                "auth_type": connection.auth_type,
                "access_token": access_token,
            }
        )

    return integrations


async def list_user_integrations(
    db: AsyncSession,
    user_id: UUID,
) -> list[IntegrationConnection]:

    result = await db.execute(
        select(IntegrationConnection).where(IntegrationConnection.user_id == user_id)
    )

    return list(result.scalars().all())


async def create_user_integration(
    db: AsyncSession,
    user_id: UUID,
    data: dict,
) -> IntegrationConnection:

    access_token = data.get("access_token")
    auth_type = data.get("auth_type", "none")

    if auth_type == "bearer" and not access_token:
        raise ValueError("Access token is required for bearer authentication")
    if auth_type == "none" and access_token:
        raise ValueError("Access token is not allowed with none authentication")

    # Validate MCP server connection before saving.
    validate_mcp_server_url(data["server_url"])
    await discover_tools(
        server_url=data["server_url"],
        access_token=access_token,
    )

    credentials_encrypted = None

    if access_token:
        credentials_encrypted = encrypt_credentials(access_token)

    integration = IntegrationConnection(
        user_id=user_id,
        provider=data["provider"],
        name=data["name"],
        server_url=data["server_url"],
        auth_type=auth_type,
        credentials_encrypted=credentials_encrypted,
        status="connected",
    )

    db.add(integration)
    await db.commit()
    await db.refresh(integration)

    return integration


async def get_user_integration_details(
    db: AsyncSession,
    user_id: UUID,
    connection_id: UUID,
) -> IntegrationConnection:

    result = await db.execute(
        select(IntegrationConnection).where(
            IntegrationConnection.id == connection_id,
            IntegrationConnection.user_id == user_id,
        )
    )

    connection = result.scalar_one_or_none()

    if connection is None:
        raise ValueError("Integration not found")

    return connection


async def delete_user_integration(
    db: AsyncSession,
    user_id: UUID,
    connection_id: UUID,
) -> None:

    result = await db.execute(
        select(IntegrationConnection).where(
            IntegrationConnection.id == connection_id,
            IntegrationConnection.user_id == user_id,
        )
    )

    connection = result.scalar_one_or_none()

    if connection is None:
        raise ValueError("Integration not found")

    await db.delete(connection)
    await db.commit()


async def create_pending_github_connection(
    db: AsyncSession,
    user_id: UUID,
) -> IntegrationConnection:
    pending_query = (
        select(IntegrationConnection)
        .where(
            IntegrationConnection.user_id == user_id,
            IntegrationConnection.provider == "github",
            IntegrationConnection.status == "pending",
        )
        .limit(1)
    )

    result = await db.execute(pending_query)
    existing = result.scalar_one_or_none()

    if existing is not None:
        return existing

    connection = IntegrationConnection(
        user_id=user_id,
        provider="github",
        name="GitHub",
        server_url=GITHUB_MCP_SERVER_URL,
        auth_type="bearer",
        status="pending",
    )

    db.add(connection)

    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()

        result = await db.execute(pending_query)
        existing = result.scalar_one_or_none()

        if existing is None:
            raise

        return existing

    await db.refresh(connection)
    return connection


async def complete_github_mcp_oauth(
    user_id: UUID,
    integration_id: UUID,
    attempt_id: UUID,
) -> None:
    now = datetime.now(timezone.utc)

    # 1. Validate ownership and atomically claim the attempt.
    async with AsyncSessionLocal() as db:
        connection_result = await db.execute(
            select(IntegrationConnection).where(
                IntegrationConnection.id == integration_id,
                IntegrationConnection.user_id == user_id,
                IntegrationConnection.provider == "github",
                IntegrationConnection.status == "pending",
                IntegrationConnection.server_url == GITHUB_MCP_SERVER_URL,
            )
        )
        connection = connection_result.scalar_one_or_none()

        if connection is None:
            raise ValueError("GitHub integration is unavailable")

        claim_result = await db.execute(
            update(IntegrationOAuthState)
            .where(
                IntegrationOAuthState.id == attempt_id,
                IntegrationOAuthState.user_id == user_id,
                IntegrationOAuthState.integration_id == integration_id,
                IntegrationOAuthState.provider == "github",
                IntegrationOAuthState.expires_at > now,
                IntegrationOAuthState.consumed_at.is_(None),
                IntegrationOAuthState.orchestration_started_at.is_(None),
            )
            .values(orchestration_started_at=now)
            .returning(IntegrationOAuthState.id)
        )

        if claim_result.scalar_one_or_none() is None:
            await db.rollback()
            raise ValueError(
                "GitHub OAuth attempt is unavailable or already processing"
            )

        await db.commit()

    # 2. Run the actual MCP OAuth handshake.
    try:
        async with create_github_mcp_session(
            user_id=user_id,
            integration_id=integration_id,
            attempt_id=attempt_id,
            allow_interactive_auth=True,
        ) as session:
            await session.list_tools()

    except Exception:
        # 3. Clean up partial user tokens after failure.
        async with AsyncSessionLocal() as db:
            await db.execute(
                update(IntegrationConnection)
                .where(
                    IntegrationConnection.id == integration_id,
                    IntegrationConnection.user_id == user_id,
                    IntegrationConnection.status == "pending",
                )
                .values(
                    credentials_encrypted=None,
                    refresh_token_encrypted=None,
                    access_token_expires_at=None,
                    refresh_token_expires_at=None,
                    scopes=None,
                )
            )

            await db.execute(
                update(IntegrationOAuthState)
                .where(
                    IntegrationOAuthState.id == attempt_id,
                    IntegrationOAuthState.user_id == user_id,
                    IntegrationOAuthState.integration_id == integration_id,
                )
                .values(
                    authorization_url=None,
                    authorization_code_encrypted=None,
                    callback_error="GitHub MCP verification failed",
                    consumed_at=datetime.now(timezone.utc),
                )
            )

            await db.commit()

        raise RuntimeError("GitHub MCP OAuth verification failed") from None

    # 4. Mark the connection as successfully connected.
    connected_at = datetime.now(timezone.utc)

    async with AsyncSessionLocal() as db:
        connection_result = await db.execute(
            update(IntegrationConnection)
            .where(
                IntegrationConnection.id == integration_id,
                IntegrationConnection.user_id == user_id,
                IntegrationConnection.provider == "github",
                IntegrationConnection.status == "pending",
                IntegrationConnection.server_url == GITHUB_MCP_SERVER_URL,
            )
            .values(
                status="connected",
                last_connected_at=connected_at,
            )
            .returning(IntegrationConnection.id)
        )

        if connection_result.scalar_one_or_none() is None:
            await db.rollback()
            raise RuntimeError("GitHub integration is no longer available")

        await db.execute(
            update(IntegrationOAuthState)
            .where(
                IntegrationOAuthState.id == attempt_id,
                IntegrationOAuthState.user_id == user_id,
                IntegrationOAuthState.integration_id == integration_id,
            )
            .values(
                authorization_url=None,
                authorization_code_encrypted=None,
                callback_error=None,
                consumed_at=connected_at,
            )
        )

        await db.commit()
