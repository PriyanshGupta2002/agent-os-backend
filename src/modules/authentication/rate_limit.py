import logging

from fastapi import Depends, HTTPException, Request, status
from redis.exceptions import RedisError

from core.config import settings
from core.rate_limit import check_rate_limit
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User

logger = logging.getLogger(__name__)


async def _enforce_rate_limit(
    request: Request,
    *,
    bucket: str,
    identifier: str,
    limit: int,
    window_seconds: int,
) -> None:
    if not settings.rate_limit_enabled:
        return

    redis_client = getattr(request.app.state, "redis", None)
    if redis_client is None or not hasattr(redis_client, "eval"):
        return

    try:
        result = await check_rate_limit(
            redis_client,
            bucket=bucket,
            identifier=identifier,
            limit=limit,
            window_seconds=window_seconds,
        )
    except (RedisError, OSError) as exc:
        if settings.rate_limit_fail_open:
            logger.warning(
                "rate_limit.check_failed bucket=%s error_type=%s",
                bucket,
                type(exc).__name__,
            )
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiter unavailable",
        ) from exc

    if not result.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={
                "Retry-After": str(result.retry_after),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
            },
        )


def rate_limit_by_ip(
    bucket: str,
    *,
    limit: int,
    window_seconds: int,
):
    async def dependency(request: Request) -> None:
        client = request.client
        identifier = client.host if client and client.host else "unknown"
        await _enforce_rate_limit(
            request,
            bucket=bucket,
            identifier=identifier,
            limit=limit,
            window_seconds=window_seconds,
        )

    return dependency


def rate_limit_by_user(
    bucket: str,
    *,
    limit: int,
    window_seconds: int,
):
    async def dependency(
        request: Request,
        current_user: User = Depends(get_current_user),
    ) -> None:
        await _enforce_rate_limit(
            request,
            bucket=bucket,
            identifier=str(current_user.id),
            limit=limit,
            window_seconds=window_seconds,
        )

    return dependency
