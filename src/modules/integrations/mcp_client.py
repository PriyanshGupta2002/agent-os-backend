from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from modules.integrations.url_validator import validate_mcp_server_url


from urllib.parse import parse_qs, urlparse
from uuid import UUID

from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
)

from core.config import settings
from modules.integrations.oauth_storage import DatabaseOAuthTokenStorage
from modules.integrations.oauth_service import (
    save_mcp_authorization_url,
    wait_for_mcp_oauth_callback,
)

MCP_HTTP_TIMEOUT = httpx2.Timeout(
    connect=10.0,
    read=120.0,
    write=30.0,
    pool=10.0,
)


class DatabaseBackedOAuthClientProvider(OAuthClientProvider):
    async def _initialize(self) -> None:
        await super()._initialize()

        tokens = self.context.current_tokens

        if tokens is not None:
            expiry_token = (
                tokens
                if tokens.expires_in is not None
                else tokens.model_copy(update={"expires_in": 0})
            )

            self.context.update_token_expiry(expiry_token)

    async def _exchange_token_authorization_code(
        self,
        auth_code: str,
        code_verifier: str,
    ):
        request = await super()._exchange_token_authorization_code(
            auth_code,
            code_verifier,
        )
        request.headers["Accept"] = "application/json"
        return request

    async def _refresh_token(self):
        request = await super()._refresh_token()
        request.headers["Accept"] = "application/json"
        return request


@asynccontextmanager
async def create_mcp_session(
    server_url: str,
    access_token: str | None = None,
) -> AsyncIterator[ClientSession]:

    headers = {}
    validate_mcp_server_url(server_url)

    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"

    async with httpx2.AsyncClient(
        headers=headers,
        timeout=MCP_HTTP_TIMEOUT,
        follow_redirects=False,
    ) as http_client:
        async with streamable_http_client(
            server_url,
            http_client=http_client,
        ) as (read_stream, write_stream):

            async with ClientSession(
                read_stream,
                write_stream,
            ) as session:

                await session.initialize()

                yield session


async def discover_tools(
    server_url: str,
    access_token: str | None = None,
):
    async with create_mcp_session(
        server_url,
        access_token,
    ) as session:

        result = await session.list_tools()

        return result.tools


async def execute_tool(
    server_url: str,
    tool_name: str,
    arguments: dict,
    access_token: str | None = None,
):
    async with create_mcp_session(
        server_url,
        access_token,
    ) as session:

        result = await session.call_tool(
            name=tool_name,
            arguments=arguments,
        )

        return result


GITHUB_MCP_SERVER_URL = "https://api.githubcopilot.com/mcp/"


@asynccontextmanager
async def create_github_mcp_session(
    user_id: UUID,
    integration_id: UUID,
    attempt_id: UUID | None = None,
    *,
    allow_interactive_auth: bool = False,
) -> AsyncIterator[ClientSession]:

    if not settings.github_client_id:
        raise RuntimeError("GitHub OAuth client ID is not configured")

    if not settings.github_client_secret:
        raise RuntimeError("GitHub OAuth client secret is not configured")

    if not settings.github_oauth_callback_url:
        raise RuntimeError("GitHub OAuth callback URL is not configured")

    if allow_interactive_auth and attempt_id is None:
        raise ValueError("OAuth attempt ID is required for interactive authorization")

    storage = DatabaseOAuthTokenStorage(
        user_id=user_id,
        integration_id=integration_id,
    )

    if await storage.get_client_info() is None:
        await storage.set_client_info(
            OAuthClientInformationFull(
                client_id=settings.github_client_id,
                client_secret=settings.github_client_secret,
                redirect_uris=[settings.github_oauth_callback_url],
                token_endpoint_auth_method="client_secret_post",
                response_types=["code"],
                grant_types=["authorization_code", "refresh_token"],
                client_name="AgentOS",
                application_type="web",
            )
        )

    metadata = OAuthClientMetadata(
        redirect_uris=[settings.github_oauth_callback_url],
        token_endpoint_auth_method="client_secret_post",
        response_types=["code"],
        grant_types=["authorization_code", "refresh_token"],
        client_name="AgentOS",
        application_type="web",
    )

    expected_state: str | None = None

    async def redirect_handler(authorization_url: str) -> None:
        nonlocal expected_state

        if not allow_interactive_auth or attempt_id is None:
            raise RuntimeError("GitHub OAuth reauthorization required")

        states = parse_qs(urlparse(authorization_url).query).get("state", [])

        if len(states) != 1:
            raise ValueError("OAuth authorization URL has no unique state")

        expected_state = states[0]

        await save_mcp_authorization_url(
            attempt_id=attempt_id,
            authorization_url=authorization_url,
        )

    async def callback_handler() -> AuthorizationCodeResult:
        if not allow_interactive_auth or attempt_id is None:
            raise RuntimeError("GitHub OAuth reauthorization required")

        if expected_state is None:
            raise RuntimeError("OAuth callback requested before authorization URL")

        return await wait_for_mcp_oauth_callback(
            attempt_id=attempt_id,
            expected_state=expected_state,
        )

    oauth_provider = DatabaseBackedOAuthClientProvider(
        server_url=GITHUB_MCP_SERVER_URL,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )

    async with httpx2.AsyncClient(
        auth=oauth_provider,
        timeout=MCP_HTTP_TIMEOUT,
        follow_redirects=False,
    ) as http_client:

        async with streamable_http_client(
            GITHUB_MCP_SERVER_URL,
            http_client=http_client,
        ) as (read_stream, write_stream):

            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session


async def discover_github_tools(
    user_id: UUID,
    integration_id: UUID,
):
    async with create_github_mcp_session(
        user_id=user_id,
        integration_id=integration_id,
        allow_interactive_auth=False,
    ) as session:
        result = await session.list_tools()
        return result.tools


async def execute_github_tool(
    user_id: UUID,
    integration_id: UUID,
    tool_name: str,
    arguments: dict,
):
    async with create_github_mcp_session(
        user_id=user_id,
        integration_id=integration_id,
        allow_interactive_auth=False,
    ) as session:
        return await session.call_tool(
            name=tool_name,
            arguments=arguments,
        )
