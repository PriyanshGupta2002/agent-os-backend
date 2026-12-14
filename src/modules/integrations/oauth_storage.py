from uuid import UUID

from mcp.client.auth.oauth2 import TokenStorage
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from core.encryption import decrypt_credentials, encrypt_credentials
from db.session import AsyncSessionLocal
from modules.integrations.models import IntegrationConnection
from datetime import datetime, timedelta, timezone
import logging
from modules.integrations.diagnostics import log_integration_operation

logger = logging.getLogger(__name__)


class DatabaseOAuthTokenStorage(TokenStorage):
    def __init__(
        self,
        user_id: UUID,
        integration_id: UUID,
    ):
        self.user_id = user_id
        self.integration_id = integration_id
        self._pending_refresh_token_expires_in: int | None = None

    def set_pending_refresh_token_expiry(self, expires_in: int | None) -> None:
        self._pending_refresh_token_expires_in = expires_in

    def clear_pending_refresh_token_expiry(self) -> None:
        self._pending_refresh_token_expires_in = None

    async def _get_connection(
        self,
        db: AsyncSession,
    ) -> IntegrationConnection:
        result = await db.execute(
            select(IntegrationConnection).where(
                IntegrationConnection.id == self.integration_id,
                IntegrationConnection.user_id == self.user_id,
                IntegrationConnection.provider == "github",
            )
        )

        connection = result.scalar_one_or_none()

        if connection is None:
            raise ValueError("GitHub integration not found")

        return connection

    async def get_tokens(self) -> OAuthToken | None:
        log_integration_operation(
            logger,
            operation="github.oauth.tokens.read",
            provider="github",
            integration_id=str(self.integration_id),
            mcp_discovery=False,
            tool_execution=False,
            outcome="started",
        )
        async with AsyncSessionLocal() as db:
            connection = await self._get_connection(db)

            if not connection.credentials_encrypted:
                return None

            access_token = decrypt_credentials(connection.credentials_encrypted)

            refresh_token = None

            if connection.refresh_token_encrypted:
                refresh_token = decrypt_credentials(connection.refresh_token_encrypted)

            now = datetime.now(timezone.utc)

            expires_in = None

            if connection.access_token_expires_at:
                expires_in = max(
                    0,
                    int((connection.access_token_expires_at - now).total_seconds()),
                )

            refresh_token_expired = (
                connection.refresh_token_expires_at
                and connection.refresh_token_expires_at <= now
            )
            if refresh_token_expired:
                refresh_token = None
                if connection.status == "connected":
                    connection.status = "reauthorization_required"
                    await db.commit()

            return OAuthToken(
                access_token=access_token,
                refresh_token=refresh_token,
                token_type="Bearer",
                scope=connection.scopes,
                expires_in=expires_in,
            )

    async def set_tokens(self, tokens: OAuthToken) -> None:
        refresh_token_expires_in = self._pending_refresh_token_expires_in
        self.clear_pending_refresh_token_expiry()
        log_integration_operation(
            logger,
            operation="github.oauth.tokens.write",
            provider="github",
            integration_id=str(self.integration_id),
            mcp_discovery=False,
            tool_execution=False,
            outcome="started",
        )
        async with AsyncSessionLocal() as db:
            connection = await self._get_connection(db)

            previous_refresh_token = None

            if connection.refresh_token_encrypted:
                previous_refresh_token = decrypt_credentials(
                    connection.refresh_token_encrypted
                )

            now = datetime.now(timezone.utc)
            connection.credentials_encrypted = encrypt_credentials(tokens.access_token)

            if tokens.refresh_token:
                connection.refresh_token_encrypted = encrypt_credentials(
                    tokens.refresh_token
                )

                if tokens.refresh_token != previous_refresh_token:
                    connection.refresh_token_expires_at = (
                        now + timedelta(seconds=refresh_token_expires_in)
                        if refresh_token_expires_in is not None
                        else None
                    )
                elif refresh_token_expires_in is not None:
                    connection.refresh_token_expires_at = now + timedelta(
                        seconds=refresh_token_expires_in
                    )

            elif previous_refresh_token is None:
                connection.refresh_token_encrypted = None
                connection.refresh_token_expires_at = None

            connection.scopes = tokens.scope

            if tokens.expires_in is not None:
                connection.access_token_expires_at = now + timedelta(
                    seconds=tokens.expires_in
                )
            else:
                connection.access_token_expires_at = None

            await db.commit()

    async def mark_reauthorization_required(self) -> None:
        async with AsyncSessionLocal() as db:
            await db.execute(
                update(IntegrationConnection)
                .where(
                    IntegrationConnection.id == self.integration_id,
                    IntegrationConnection.user_id == self.user_id,
                    IntegrationConnection.provider == "github",
                    IntegrationConnection.status == "connected",
                )
                .values(status="reauthorization_required")
            )
            await db.commit()

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        async with AsyncSessionLocal() as db:
            connection = await self._get_connection(db)

            if not connection.oauth_client_info_encrypted:
                return None

            client_info_json = decrypt_credentials(
                connection.oauth_client_info_encrypted
            )

            return OAuthClientInformationFull.model_validate_json(client_info_json)

    async def set_client_info(
        self,
        client_info: OAuthClientInformationFull,
    ) -> None:
        async with AsyncSessionLocal() as db:
            connection = await self._get_connection(db)

            connection.oauth_client_info_encrypted = encrypt_credentials(
                client_info.model_dump_json()
            )

            await db.commit()
