from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
import asyncio
import json
import logging
import re
from urllib.parse import parse_qs, urlparse
from uuid import UUID

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from modules.integrations.errors import RetryableToolError
from modules.integrations.url_validator import validate_mcp_server_url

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
from modules.integrations.diagnostics import log_integration_operation
from redis.asyncio import Redis

MCP_HTTP_TIMEOUT = httpx2.Timeout(
    connect=10.0,
    read=120.0,
    write=30.0,
    pool=10.0,
)
logger = logging.getLogger(__name__)
GITHUB_OAUTH_TOKEN_URL = "https://github.com/login/oauth/access_token"
_github_integration_locks: dict[UUID, asyncio.Lock] = {}


def _sanitize_oauth_response_body(
    body: bytes,
    secrets_to_redact: list[str],
) -> dict[str, object]:
    if len(body) > 8192:
        return {"body_redacted": True, "byte_length": len(body)}

    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None

    if isinstance(payload, dict):
        safe_payload = {
            key: value
            for key, value in payload.items()
            if key in {"error", "error_description", "message"}
            and isinstance(value, str)
        }
        if not safe_payload:
            return {
                "body_redacted": True,
                "body_format": "json",
                "byte_length": len(body),
            }
        text = json.dumps(safe_payload)
    else:
        text = body.decode("utf-8", errors="replace")

    for secret in secrets_to_redact:
        if secret:
            text = text.replace(secret, "[REDACTED]")

    text = re.sub(
        r"(?i)\b(?:gh[opusr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)\b",
        "[REDACTED]",
        text,
    )
    text = re.sub(
        r"(?i)(access_token|refresh_token|client_secret|authorization_code)"
        r"([\"']?\s*[:=]\s*[\"']?)[^&,\s\"']+",
        r"\1\2[REDACTED]",
        text,
    )
    return {"text": text[:1000], "byte_length": len(body)}


def _response_secrets(provider: OAuthClientProvider) -> list[str]:
    secrets_to_redact: list[str] = []
    current_tokens = provider.context.current_tokens
    if current_tokens is not None:
        secrets_to_redact.extend(
            value
            for value in (current_tokens.access_token, current_tokens.refresh_token)
            if value
        )

    client_info = provider.context.client_info
    if client_info is not None:
        secrets_to_redact.extend(
            value
            for value in (client_info.client_id, client_info.client_secret)
            if value
        )
    return secrets_to_redact


def _refresh_token_expires_in(body: bytes) -> int | None:
    try:
        value = json.loads(body).get("refresh_token_expires_in")
    except (AttributeError, json.JSONDecodeError, UnicodeDecodeError):
        return None

    if isinstance(value, bool):
        return None
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _is_invalid_refresh_token(status_code: int, body: bytes) -> bool:
    if status_code not in {400, 401}:
        return False
    try:
        error = json.loads(body).get("error")
    except (AttributeError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return error in {
        "bad_refresh_token",
        "expired_token",
        "invalid_grant",
        "invalid_refresh_token",
    }


@asynccontextmanager
async def _github_integration_lock(
    integration_id: UUID,
    redis: Redis | None,
    timeout: int = 180,
):
    if redis is not None:
        async with redis.lock(
            f"agentos:github-oauth-refresh:{integration_id}",
            timeout=timeout,
            blocking_timeout=120,
        ):
            yield
        return

    lock = _github_integration_locks.setdefault(integration_id, asyncio.Lock())
    async with lock:
        yield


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

    def _get_token_endpoint(self) -> str:
        return GITHUB_OAUTH_TOKEN_URL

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
        request.url = httpx2.URL(GITHUB_OAUTH_TOKEN_URL)
        request.headers["Accept"] = "application/json"
        form_parameter_names = sorted(
            parse_qs(request.content.decode("utf-8")).keys()
        )
        log_integration_operation(
            logger,
            operation="github.oauth.refresh_request",
            provider="github",
            integration_id=str(self.context.storage.integration_id),
            mcp_discovery=False,
            tool_execution=False,
            outcome="started",
            details={
                "token_endpoint": GITHUB_OAUTH_TOKEN_URL,
                "http_method": request.method,
                "form_parameter_names": form_parameter_names,
            },
        )
        return request

    async def _handle_token_response(self, response: httpx2.Response) -> None:
        if response.status_code not in {200, 201}:
            await super()._handle_token_response(response)
            return

        body = await response.aread()
        storage = self.context.storage
        if isinstance(storage, DatabaseOAuthTokenStorage):
            storage.set_pending_refresh_token_expiry(_refresh_token_expires_in(body))
        try:
            await super()._handle_token_response(response)
        finally:
            if isinstance(storage, DatabaseOAuthTokenStorage):
                storage.clear_pending_refresh_token_expiry()

    async def _handle_refresh_response(self, response: httpx2.Response) -> bool:
        body = await response.aread()
        sanitized_body = _sanitize_oauth_response_body(
            body,
            _response_secrets(self),
        )
        storage = self.context.storage

        if response.status_code == 200 and isinstance(
            storage, DatabaseOAuthTokenStorage
        ):
            storage.set_pending_refresh_token_expiry(_refresh_token_expires_in(body))
        elif _is_invalid_refresh_token(response.status_code, body):
            marker = getattr(storage, "mark_reauthorization_required", None)
            if marker is not None:
                await marker()

        try:
            succeeded = await super()._handle_refresh_response(response)
        finally:
            if isinstance(storage, DatabaseOAuthTokenStorage):
                storage.clear_pending_refresh_token_expiry()

        log_integration_operation(
            logger,
            operation="github.oauth.refresh_response",
            provider="github",
            integration_id=str(storage.integration_id),
            mcp_discovery=False,
            tool_execution=False,
            outcome="succeeded" if succeeded else "failed",
            details={
                "http_status": response.status_code,
                "sanitized_response_body": sanitized_body,
            },
            level=logging.INFO if succeeded else logging.WARNING,
        )
        return succeeded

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


def _transient_mcp_category(exc: BaseException) -> str | None:
    """Classify transport-level MCP failures without relying on provider names."""
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (httpx2.TimeoutException, TimeoutError)):
            return "timeout"
        if isinstance(current, (httpx2.NetworkError, ConnectionError)):
            return "network_error"
        if isinstance(current, MCPError):
            message = str(current).casefold()
            if any(
                marker in message
                for marker in (
                    "stream ended",
                    "connection",
                    "disconnected",
                    "closed",
                    "broken pipe",
                )
            ):
                return "transport_error"
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return None


def _raise_transient_mcp_error(exc: Exception) -> None:
    category = _transient_mcp_category(exc)
    if category is None:
        return
    logger.warning(
        "MCP transport failure category=%s error_type=%s",
        category,
        type(exc).__name__,
    )
    raise RetryableToolError(
        "MCP connection interrupted or timed out. Please retry.",
        category=category,
    ) from None


async def execute_tool(
    server_url: str,
    tool_name: str,
    arguments: dict,
    access_token: str | None = None,
):
    try:
        async with create_mcp_session(
            server_url,
            access_token,
        ) as session:

            result = await session.call_tool(
                name=tool_name,
                arguments=arguments,
            )

            return result
    except RetryableToolError:
        raise
    except Exception as exc:
        _raise_transient_mcp_error(exc)
        raise


GITHUB_MCP_SERVER_URL = "https://api.githubcopilot.com/mcp/"


@asynccontextmanager
async def create_github_mcp_session(
    user_id: UUID,
    integration_id: UUID,
    attempt_id: UUID | None = None,
    *,
    allow_interactive_auth: bool = False,
    redis: Redis | None = None,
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

    async with _github_integration_lock(
        integration_id,
        redis,
        timeout=900 if allow_interactive_auth else 300,
    ):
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
    redis: Redis | None = None,
):
    log_integration_operation(
        logger,
        operation="github.tools.discover",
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
            allow_interactive_auth=False,
            redis=redis,
        ) as session:
            result = await session.list_tools()
    except Exception as exc:
        log_integration_operation(
            logger,
            operation="github.tools.discover",
            provider="github",
            integration_id=str(integration_id),
            mcp_discovery=True,
            tool_execution=False,
            outcome="failed",
            error_type=type(exc).__name__,
        )
        raise

    log_integration_operation(
        logger,
        operation="github.tools.discover",
        provider="github",
        integration_id=str(integration_id),
        mcp_discovery=True,
        tool_execution=False,
        outcome="succeeded",
    )
    return result.tools


async def execute_github_tool(
    user_id: UUID,
    integration_id: UUID,
    tool_name: str,
    arguments: dict,
    redis: Redis | None = None,
):
    log_integration_operation(
        logger,
        operation="github.tool.execute",
        provider="github",
        integration_id=str(integration_id),
        tool_name=tool_name,
        mcp_discovery=False,
        tool_execution=True,
        outcome="started",
    )
    try:
        async with create_github_mcp_session(
            user_id=user_id,
            integration_id=integration_id,
            allow_interactive_auth=False,
            redis=redis,
        ) as session:
            return await session.call_tool(
                name=tool_name,
                arguments=arguments,
            )
    except RetryableToolError:
        raise
    except Exception as exc:
        _raise_transient_mcp_error(exc)
        raise
