import logging
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError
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
from modules.integrations.oauth_storage import DatabaseOAuthTokenStorage
from modules.integrations.oauth_service import get_github_user
from modules.integrations.tool_factory import convert_mcp_tool
from core.encryption import encrypt_credentials
from db.session import AsyncSessionLocal
from modules.integrations.url_validator import validate_mcp_server_url
from sqlalchemy.exc import IntegrityError
from modules.integrations.diagnostics import log_integration_operation
from modules.integrations.tool_cache import (
    cache_tool_definitions,
    get_cached_tool_definitions,
    invalidate_tool_definitions,
)

logger = logging.getLogger(__name__)


async def invalidate_user_integration_tool_cache(
    redis: Redis | None,
    *,
    user_id: UUID,
    integration_id: UUID,
    provider: str,
) -> None:
    if redis is None:
        return

    try:
        await invalidate_tool_definitions(
            redis,
            user_id=user_id,
            integration_id=integration_id,
            provider=provider,
        )
    except RedisError as exc:
        log_integration_operation(
            logger,
            operation="integration.tools.cache_invalidate",
            provider=provider,
            integration_id=str(integration_id),
            mcp_discovery=False,
            tool_execution=False,
            outcome="failed",
            error_type=type(exc).__name__,
            level=logging.WARNING,
        )


async def _discover_integration_tools(
    *,
    redis: Redis | None,
    user_id: UUID,
    integration: dict,
    force_refresh: bool = False,
):
    integration_id = integration["id"]
    provider = integration["provider"]

    if redis is not None and not force_refresh:
        try:
            cached_tools = await get_cached_tool_definitions(
                redis,
                user_id=user_id,
                integration_id=integration_id,
                provider=provider,
            )
        except RedisError as exc:
            log_integration_operation(
                logger,
                operation="integration.tools.cache_read",
                provider=provider,
                integration_id=str(integration_id),
                mcp_discovery=False,
                tool_execution=False,
                outcome="failed",
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )
        else:
            if cached_tools is not None:
                log_integration_operation(
                    logger,
                    operation="integration.tools.cache_read",
                    provider=provider,
                    integration_id=str(integration_id),
                    mcp_discovery=False,
                    tool_execution=False,
                    outcome="hit",
                )
                return cached_tools

    log_integration_operation(
        logger,
        operation="integration.tools.discover",
        provider=provider,
        integration_id=str(integration_id),
        mcp_discovery=True,
        tool_execution=False,
        outcome="started",
    )
    try:
        if provider == "github":
            if redis is None:
                tools = await discover_github_tools(
                    user_id=user_id,
                    integration_id=integration_id,
                )
            else:
                tools = await discover_github_tools(
                    user_id=user_id,
                    integration_id=integration_id,
                    redis=redis,
                )
        else:
            tools = await discover_tools(
                server_url=integration["server_url"],
                access_token=integration["access_token"],
            )
    except Exception as exc:
        log_integration_operation(
            logger,
            operation="integration.tools.discover",
            provider=provider,
            integration_id=str(integration_id),
            mcp_discovery=True,
            tool_execution=False,
            outcome="failed",
            error_type=type(exc).__name__,
            level=logging.WARNING,
        )
        raise

    log_integration_operation(
        logger,
        operation="integration.tools.discover",
        provider=provider,
        integration_id=str(integration_id),
        mcp_discovery=True,
        tool_execution=False,
        outcome="succeeded",
    )
    if redis is not None:
        try:
            await cache_tool_definitions(
                redis,
                user_id=user_id,
                integration_id=integration_id,
                provider=provider,
                tools=tools,
            )
        except Exception as exc:
            log_integration_operation(
                logger,
                operation="integration.tools.cache_write",
                provider=provider,
                integration_id=str(integration_id),
                mcp_discovery=False,
                tool_execution=False,
                outcome="failed",
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )

    return tools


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
    redis: Redis | None = None,
):
    integration = await get_user_integration(
        db=db,
        user_id=user_id,
        connection_id=connection_id,
    )

    await invalidate_user_integration_tool_cache(
        redis,
        user_id=user_id,
        integration_id=integration["id"],
        provider=integration["provider"],
    )

    return await _discover_integration_tools(
        redis=redis,
        user_id=user_id,
        integration=integration,
        force_refresh=True,
    )


async def build_user_integration_tools(
    db: AsyncSession,
    user_id: UUID,
    redis: Redis | None = None,
):
    integrations = await get_user_integrations(
        db=db,
        user_id=user_id,
    )

    all_tools = []
    for integration in integrations:
        try:
            mcp_tools = await _discover_integration_tools(
                redis=redis,
                user_id=user_id,
                integration=integration,
            )
        except Exception:
            continue

        log_integration_operation(
            logger,
            operation="agent.integration_tools.provider",
            provider=integration["provider"],
            integration_id=str(integration["id"]),
            mcp_discovery=False,
            tool_execution=False,
            outcome="tools_loaded",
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
            if redis is None:
                tool = convert_mcp_tool(
                    mcp_tool=mcp_tool,
                    resolve_connection=resolve_connection,
                    provider=integration["provider"],
                    integration_id=str(integration["id"]),
                    integration_name=integration.get("name"),
                )
            else:
                tool = convert_mcp_tool(
                    mcp_tool=mcp_tool,
                    resolve_connection=resolve_connection,
                    provider=integration["provider"],
                    integration_id=str(integration["id"]),
                    integration_name=integration.get("name"),
                    redis=redis,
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
    redis: Redis | None = None,
) -> IntegrationConnection:

    access_token = data.get("access_token")
    auth_type = data.get("auth_type", "none")

    if auth_type == "bearer" and not access_token:
        raise ValueError("Access token is required for bearer authentication")
    if auth_type == "none" and access_token:
        raise ValueError("Access token is not allowed with none authentication")

    # "github" selects the OAuth code path; it is not available to custom servers.
    if data["provider"].strip().lower() == "github":
        raise ValueError("Use the GitHub connect flow for GitHub integrations")

    # Validate MCP server connection before saving.
    validate_mcp_server_url(data["server_url"])
    mcp_tools = await discover_tools(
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

    if redis is not None:
        try:
            await cache_tool_definitions(
                redis,
                user_id=user_id,
                integration_id=integration.id,
                provider=integration.provider,
                tools=mcp_tools,
            )
        except Exception as exc:
            log_integration_operation(
                logger,
                operation="integration.tools.cache_write",
                provider=integration.provider,
                integration_id=str(integration.id),
                mcp_discovery=False,
                tool_execution=False,
                outcome="failed",
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )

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
    redis: Redis | None = None,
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
    if redis is not None:
        await invalidate_user_integration_tool_cache(
            redis,
            user_id=user_id,
            integration_id=connection_id,
            provider=connection.provider,
        )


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


async def prepare_github_reconnect(
    db: AsyncSession,
    user_id: UUID,
    integration_id: UUID,
    redis: Redis | None = None,
) -> IntegrationConnection:
    result = await db.execute(
        select(IntegrationConnection)
        .where(
            IntegrationConnection.id == integration_id,
            IntegrationConnection.user_id == user_id,
            IntegrationConnection.provider == "github",
            IntegrationConnection.status.in_(("connected", "reauthorization_required")),
        )
        .with_for_update()
    )
    connection = result.scalar_one_or_none()

    if connection is None:
        raise ValueError("GitHub integration not found or cannot be reconnected")

    connection.status = "reauthorization_required"
    connection.credentials_encrypted = None
    connection.refresh_token_encrypted = None
    connection.access_token_expires_at = None
    connection.refresh_token_expires_at = None
    connection.scopes = None
    await db.commit()
    await db.refresh(connection)

    await invalidate_user_integration_tool_cache(
        redis,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )
    return connection


async def complete_github_mcp_oauth(
    user_id: UUID,
    integration_id: UUID,
    attempt_id: UUID,
    redis: Redis | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    expected_github_account_id: str | None = None

    # 1. Validate ownership and atomically claim the attempt.
    async with AsyncSessionLocal() as db:
        connection_result = await db.execute(
            select(IntegrationConnection).where(
                IntegrationConnection.id == integration_id,
                IntegrationConnection.user_id == user_id,
                IntegrationConnection.provider == "github",
                IntegrationConnection.status.in_(
                    ("pending", "reauthorization_required")
                ),
                IntegrationConnection.server_url == GITHUB_MCP_SERVER_URL,
            )
        )
        connection = connection_result.scalar_one_or_none()

        if connection is None:
            raise ValueError("GitHub integration is unavailable")

        expected_github_account_id = connection.provider_account_id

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
    await invalidate_user_integration_tool_cache(
        redis,
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
    )
    log_integration_operation(
        logger,
        operation="github.oauth.connection_verify",
        provider="github",
        integration_id=str(integration_id),
        mcp_discovery=True,
        tool_execution=False,
        outcome="started",
    )
    try:
        async with create_github_mcp_session(
            user_id=user_id,
            integration_id=integration_id,
            attempt_id=attempt_id,
            allow_interactive_auth=True,
            redis=redis,
        ) as session:
            mcp_tools = (await session.list_tools()).tools
        tokens = await DatabaseOAuthTokenStorage(
            user_id=user_id,
            integration_id=integration_id,
        ).get_tokens()
        if tokens is None:
            raise RuntimeError("GitHub OAuth did not persist an access token")

        github_user = await get_github_user(tokens.access_token)
        github_account_id = str(github_user["github_id"])
        if (
            expected_github_account_id is not None
            and github_account_id != str(expected_github_account_id)
        ):
            raise ValueError("GitHub account does not match the connected account")

    except Exception as exc:
        log_integration_operation(
            logger,
            operation="github.oauth.connection_verify",
            provider="github",
            integration_id=str(integration_id),
            mcp_discovery=True,
            tool_execution=False,
            outcome="failed",
            error_type=type(exc).__name__,
        )
        # 3. Clean up partial user tokens after failure.
        async with AsyncSessionLocal() as db:
            await db.execute(
                update(IntegrationConnection)
                .where(
                    IntegrationConnection.id == integration_id,
                    IntegrationConnection.user_id == user_id,
                    IntegrationConnection.status.in_(
                        ("pending", "reauthorization_required")
                    ),
                )
                .values(
                    credentials_encrypted=None,
                    refresh_token_encrypted=None,
                    access_token_expires_at=None,
                    refresh_token_expires_at=None,
                    scopes=None,
                    status="reauthorization_required",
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
                    callback_error=(
                        "github_account_mismatch"
                        if isinstance(exc, ValueError)
                        and "does not match" in str(exc)
                        else "GitHub MCP verification failed"
                    ),
                    consumed_at=datetime.now(timezone.utc),
                )
            )

            await db.commit()

        raise RuntimeError("GitHub MCP OAuth verification failed") from None
    log_integration_operation(
        logger,
        operation="github.oauth.connection_verify",
        provider="github",
        integration_id=str(integration_id),
        mcp_discovery=True,
        tool_execution=False,
        outcome="succeeded",
    )

    # 4. Mark the connection as successfully connected.
    connected_at = datetime.now(timezone.utc)

    async with AsyncSessionLocal() as db:
        connection_result = await db.execute(
            update(IntegrationConnection)
            .where(
                IntegrationConnection.id == integration_id,
                IntegrationConnection.user_id == user_id,
                IntegrationConnection.provider == "github",
                IntegrationConnection.status.in_(
                    ("pending", "reauthorization_required")
                ),
                IntegrationConnection.server_url == GITHUB_MCP_SERVER_URL,
            )
            .values(
                status="connected",
                last_connected_at=connected_at,
                provider_account_id=github_account_id,
                provider_account_login=github_user["github_login"],
                provider_avatar_url=github_user.get("avatar_url"),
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

    if redis is not None:
        try:
            await cache_tool_definitions(
                redis,
                user_id=user_id,
                integration_id=integration_id,
                provider="github",
                tools=mcp_tools,
            )
        except Exception as exc:
            log_integration_operation(
                logger,
                operation="integration.tools.cache_write",
                provider="github",
                integration_id=str(integration_id),
                mcp_discovery=False,
                tool_execution=False,
                outcome="failed",
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )
