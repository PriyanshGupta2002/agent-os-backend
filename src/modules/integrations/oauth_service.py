import base64
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID
import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.encryption import encrypt_credentials, decrypt_credentials
from modules.integrations.models import IntegrationOAuthState, IntegrationConnection
from sqlalchemy import select, update
from db.session import AsyncSessionLocal
import asyncio

from mcp.shared.auth import AuthorizationCodeResult

OAUTH_STATE_TTL_MINUTES = 10
GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"


def generate_pkce_pair() -> tuple[str, str]:
    """
    Generate PKCE verifier and S256 challenge.
    """
    verifier = secrets.token_urlsafe(64)

    challenge_bytes = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(challenge_bytes).decode("ascii").rstrip("=")

    return verifier, challenge


def hash_oauth_state(state: str) -> str:
    return hashlib.sha256(state.encode("utf-8")).hexdigest()


async def create_github_oauth_url(
    db: AsyncSession,
    user_id: UUID,
) -> str:
    """
    Create a GitHub OAuth authorization URL and persist
    the corresponding state and encrypted PKCE verifier.
    """
    if not settings.github_client_id:
        raise RuntimeError("GitHub OAuth client ID is not configured")

    if not settings.github_oauth_callback_url:
        raise RuntimeError("GitHub OAuth callback URL is not configured")

    state = secrets.token_urlsafe(32)
    code_verifier, code_challenge = generate_pkce_pair()

    oauth_state = IntegrationOAuthState(
        state_hash=hash_oauth_state(state),
        provider="github",
        user_id=user_id,
        code_verifier_encrypted=encrypt_credentials(code_verifier),
        redirect_uri=settings.github_oauth_callback_url,
        expires_at=datetime.now(timezone.utc)
        + timedelta(minutes=OAUTH_STATE_TTL_MINUTES),
    )

    db.add(oauth_state)
    await db.commit()

    params = {
        "client_id": settings.github_client_id,
        "redirect_uri": settings.github_oauth_callback_url,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "scope": "repo read:user user:email",
    }

    from urllib.parse import urlencode

    return f"{GITHUB_AUTHORIZE_URL}?{urlencode(params)}"


async def consume_oauth_state(
    db: AsyncSession,
    state: str,
    provider: str = "github",
) -> dict:
    """
    Validate and atomically consume an OAuth state.
    A state can only be consumed once.
    """
    now = datetime.now(timezone.utc)

    result = await db.execute(
        update(IntegrationOAuthState)
        .where(
            IntegrationOAuthState.state_hash == hash_oauth_state(state),
            IntegrationOAuthState.provider == provider,
            IntegrationOAuthState.expires_at > now,
            IntegrationOAuthState.consumed_at.is_(None),
        )
        .values(consumed_at=now)
        .returning(IntegrationOAuthState)
    )

    oauth_state = result.scalar_one_or_none()

    if oauth_state is None:
        await db.rollback()
        raise ValueError("Invalid, expired, or already consumed OAuth state")

    await db.commit()

    code_verifier = decrypt_credentials(oauth_state.code_verifier_encrypted)

    return {
        "user_id": oauth_state.user_id,
        "code_verifier": code_verifier,
        "redirect_uri": oauth_state.redirect_uri,
    }


async def exchange_github_code(
    code: str,
    code_verifier: str,
    redirect_uri: str,
) -> dict:
    """
    Exchange GitHub authorization code for access and refresh tokens.
    """
    if not settings.github_client_id or not settings.github_client_secret:
        raise RuntimeError("GitHub OAuth credentials are not configured")

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(
            "https://github.com/login/oauth/access_token",
            headers={
                "Accept": "application/json",
            },
            data={
                "client_id": settings.github_client_id,
                "client_secret": settings.github_client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
        )

        response.raise_for_status()
        token_data = response.json()

    if "error" in token_data:
        raise ValueError("GitHub authorization code exchange failed")

    access_token = token_data.get("access_token")
    refresh_token = token_data.get("refresh_token")

    if not access_token or not refresh_token:
        raise ValueError("GitHub did not return the expected OAuth tokens")

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_in": token_data.get("expires_in"),
        "refresh_token_expires_in": token_data.get("refresh_token_expires_in"),
        "scope": token_data.get("scope", ""),
        "token_type": token_data.get("token_type", "bearer"),
    }


async def get_github_user(access_token: str) -> dict:
    """
    Fetch the authenticated GitHub user's identity.
    """
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(
            "https://api.github.com/user",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

        response.raise_for_status()
        user_data = response.json()

    if not user_data.get("id") or not user_data.get("login"):
        raise ValueError("Unable to identify GitHub account")

    return {
        "github_id": user_data["id"],
        "github_login": user_data["login"],
        "avatar_url": user_data.get("avatar_url"),
    }


OAUTH_ATTEMPT_TTL_MINUTES = 10


async def create_mcp_oauth_attempt(
    user_id: UUID,
    integration_id: UUID,
    *,
    db: AsyncSession | None = None,
    commit: bool = True,
) -> UUID:
    """
    Reuse an active OAuth attempt or create a new one.
    Serialize attempt creation using the integration row lock.
    """
    if db is None:
        async with AsyncSessionLocal() as session:
            return await _create_mcp_oauth_attempt_in_session(
                session,
                user_id,
                integration_id,
                commit=commit,
            )
    return await _create_mcp_oauth_attempt_in_session(
        db,
        user_id,
        integration_id,
        commit=commit,
    )


async def _create_mcp_oauth_attempt_in_session(
    db: AsyncSession,
    user_id: UUID,
    integration_id: UUID,
    *,
    commit: bool,
) -> UUID:
    now = datetime.now(timezone.utc)

    if not settings.github_oauth_callback_url:
        raise RuntimeError("GitHub OAuth callback URL is not configured")

    # Lock the integration row to prevent concurrent attempt creation.
    result = await db.execute(
        select(IntegrationConnection)
        .where(
            IntegrationConnection.id == integration_id,
            IntegrationConnection.user_id == user_id,
            IntegrationConnection.provider == "github",
        )
        .with_for_update()
    )

    connection = result.scalar_one_or_none()

    if connection is None or connection.status not in {
        "pending",
        "reauthorization_required",
    }:
        raise ValueError("GitHub integration is not awaiting authorization")

    # Reuse an unexpired attempt that is still waiting for callback,
    # or whose callback has been consumed but OAuth verification is running.
    active_attempt_query = (
        select(IntegrationOAuthState)
        .where(
            IntegrationOAuthState.user_id == user_id,
            IntegrationOAuthState.integration_id == integration_id,
            IntegrationOAuthState.provider == "github",
            IntegrationOAuthState.expires_at > now,
            IntegrationOAuthState.consumed_at.is_(None),
            IntegrationOAuthState.callback_error.is_(None),
        )
        .order_by(IntegrationOAuthState.created_at.desc())
        .limit(1)
    )

    result = await db.execute(active_attempt_query)
    existing_attempt = result.scalar_one_or_none()

    if existing_attempt is not None:
        attempt_id = existing_attempt.id
        if commit:
            await db.rollback()
        return attempt_id

    attempt = IntegrationOAuthState(
        user_id=user_id,
        integration_id=integration_id,
        provider="github",
        redirect_uri=settings.github_oauth_callback_url,
        expires_at=now + timedelta(minutes=OAUTH_ATTEMPT_TTL_MINUTES),
    )

    db.add(attempt)
    if commit:
        await db.commit()
        await db.refresh(attempt)
    else:
        await db.flush()
    return attempt.id


async def save_mcp_authorization_url(
    attempt_id: UUID,
    authorization_url: str,
) -> None:
    """
    Persist the SDK-generated OAuth state hash before publishing the URL.
    """
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(authorization_url)
    state_values = parse_qs(parsed.query).get("state")

    if not state_values or len(state_values) != 1:
        raise ValueError("OAuth authorization URL has no valid state")

    state_hash = hash_oauth_state(state_values[0])

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            update(IntegrationOAuthState)
            .where(
                IntegrationOAuthState.id == attempt_id,
                IntegrationOAuthState.provider == "github",
                IntegrationOAuthState.expires_at > datetime.now(timezone.utc),
                IntegrationOAuthState.state_hash.is_(None),
            )
            .values(
                state_hash=state_hash,
                authorization_url=encrypt_credentials(authorization_url),
            )
        )

        if result.rowcount != 1:
            await db.rollback()
            raise ValueError("OAuth attempt is invalid or expired")

        await db.commit()


async def save_mcp_oauth_callback(
    state: str,
    code: str | None = None,
    error: str | None = None,
    iss: str | None = None,
) -> UUID:
    """
    Persist the GitHub callback against its matching pending attempt.
    """
    if bool(code) == bool(error):
        raise ValueError("Callback must contain either code or error")

    state_hash = hash_oauth_state(state)
    now = datetime.now(timezone.utc)

    values = {
        "authorization_code_encrypted": (encrypt_credentials(code) if code else None),
        "callback_error": error[:255] if error else None,
        "callback_iss": iss,
        "callback_received_at": now,
    }

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            update(IntegrationOAuthState)
            .where(
                IntegrationOAuthState.state_hash == state_hash,
                IntegrationOAuthState.provider == "github",
                IntegrationOAuthState.expires_at > now,
                IntegrationOAuthState.callback_received_at.is_(None),
                IntegrationOAuthState.consumed_at.is_(None),
            )
            .values(**values)
            .returning(IntegrationOAuthState.id)
        )

        attempt_id = result.scalar_one_or_none()

        if attempt_id is None:
            await db.rollback()
            raise ValueError("Invalid, expired, or already used OAuth callback")

        await db.commit()

        return attempt_id


async def wait_for_mcp_oauth_callback(
    attempt_id: UUID,
    expected_state: str,
) -> AuthorizationCodeResult:
    """
    Wait for a GitHub callback and consume its authorization code once.
    """
    poll_interval = 1
    deadline = datetime.now(timezone.utc) + timedelta(minutes=OAUTH_ATTEMPT_TTL_MINUTES)

    while datetime.now(timezone.utc) < deadline:
        now = datetime.now(timezone.utc)

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                update(IntegrationOAuthState)
                .where(
                    IntegrationOAuthState.id == attempt_id,
                    IntegrationOAuthState.provider == "github",
                    IntegrationOAuthState.expires_at > now,
                    IntegrationOAuthState.callback_received_at.is_not(None),
                    IntegrationOAuthState.consumed_at.is_(None),
                )
                .values(consumed_at=now)
                .returning(
                    IntegrationOAuthState.authorization_code_encrypted,
                    IntegrationOAuthState.callback_error,
                    IntegrationOAuthState.callback_iss,
                )
            )

            callback = result.one_or_none()

            if callback is not None:
                await db.commit()

                if callback.callback_error:
                    raise ValueError(
                        f"GitHub authorization failed: {callback.callback_error}"
                    )

                if not callback.authorization_code_encrypted:
                    raise ValueError("GitHub authorization code is missing")

                code = decrypt_credentials(callback.authorization_code_encrypted)

                return AuthorizationCodeResult(
                    code=code,
                    state=expected_state,
                    iss=callback.callback_iss,
                )

        await asyncio.sleep(poll_interval)

    raise TimeoutError("GitHub OAuth authorization timed out")


async def get_mcp_oauth_attempt(
    db: AsyncSession,
    user_id: UUID,
    attempt_id: UUID,
) -> dict:
    result = await db.execute(
        select(
            IntegrationOAuthState,
            IntegrationConnection.status.label("connection_status"),
        )
        .outerjoin(
            IntegrationConnection,
            IntegrationOAuthState.integration_id == IntegrationConnection.id,
        )
        .where(
            IntegrationOAuthState.id == attempt_id,
            IntegrationOAuthState.user_id == user_id,
        )
    )

    row = result.one_or_none()

    if row is None:
        raise ValueError("OAuth attempt not found")

    attempt = row[0]
    connection_status = row.connection_status

    now = datetime.now(timezone.utc)

    if connection_status == "connected":
        current_status = "connected"
        error = None
    elif attempt.callback_error:
        current_status = "failed"
        error = (
            "The GitHub account does not match the previously connected account"
            if attempt.callback_error == "github_account_mismatch"
            else "GitHub authorization or connection verification failed"
        )
    elif attempt.expires_at <= now:
        current_status = "expired"
        error = "GitHub OAuth attempt expired"
    elif connection_status is None:
        current_status = "failed"
        error = "GitHub integration is no longer available"
    else:
        current_status = "pending"
        error = None

    authorization_url = None

    if (
        current_status == "pending"
        and attempt.callback_received_at is None
        and attempt.authorization_url is not None
    ):
        authorization_url = decrypt_credentials(attempt.authorization_url)

    return {
        "attempt_id": attempt.id,
        "authorization_url": authorization_url,
        "callback_received": attempt.callback_received_at is not None,
        "expires_at": attempt.expires_at,
        "status": current_status,
        "error": error,
    }
