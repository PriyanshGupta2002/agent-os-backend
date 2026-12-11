from uuid import UUID

from mcp.client.auth.oauth2 import TokenStorage
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.encryption import decrypt_credentials, encrypt_credentials
from db.session import AsyncSessionLocal
from modules.integrations.models import IntegrationConnection
from datetime import datetime, timedelta, timezone


class DatabaseOAuthTokenStorage(TokenStorage):
    def __init__(
        self,
        user_id: UUID,
        integration_id: UUID,
    ):
        self.user_id = user_id
        self.integration_id = integration_id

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

            if (
                connection.refresh_token_expires_at
                and connection.refresh_token_expires_at <= now
            ):
                refresh_token = None

            return OAuthToken(
                access_token=access_token,
                refresh_token=refresh_token,
                token_type="Bearer",
                scope=connection.scopes,
                expires_in=expires_in,
            )

    async def set_tokens(self, tokens: OAuthToken) -> None:
        async with AsyncSessionLocal() as db:
            connection = await self._get_connection(db)

            previous_refresh_token = None

            if connection.refresh_token_encrypted:
                previous_refresh_token = decrypt_credentials(
                    connection.refresh_token_encrypted
                )

            connection.credentials_encrypted = encrypt_credentials(tokens.access_token)

            if tokens.refresh_token:
                connection.refresh_token_encrypted = encrypt_credentials(
                    tokens.refresh_token
                )

                # A rotated refresh token has an unknown expiry.
                if tokens.refresh_token != previous_refresh_token:
                    connection.refresh_token_expires_at = None

            elif previous_refresh_token is None:
                connection.refresh_token_encrypted = None

            connection.scopes = tokens.scope

            if tokens.expires_in is not None:
                connection.access_token_expires_at = datetime.now(
                    timezone.utc
                ) + timedelta(seconds=tokens.expires_in)
            else:
                connection.access_token_expires_at = None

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
