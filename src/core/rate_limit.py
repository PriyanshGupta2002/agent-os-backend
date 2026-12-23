from dataclasses import dataclass
import time

from redis.asyncio import Redis

FIXED_WINDOW_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int


def build_rate_limit_key(
    bucket: str,
    identifier: str,
    window_seconds: int,
    now: float | None = None,
) -> tuple[str, int]:
    timestamp = int(time.time() if now is None else now)
    window_start = (timestamp // window_seconds) * window_seconds
    key = f"agentos:ratelimit:{bucket}:{identifier}:{window_start}"
    return key, timestamp


async def check_rate_limit(
    redis: Redis,
    *,
    bucket: str,
    identifier: str,
    limit: int,
    window_seconds: int,
    now: float | None = None,
) -> RateLimitResult:
    key, timestamp = build_rate_limit_key(
        bucket,
        identifier,
        window_seconds,
        now=now,
    )
    window_end = ((timestamp // window_seconds) + 1) * window_seconds
    ttl_seconds = max(1, window_end - timestamp)

    result = await redis.eval(
        FIXED_WINDOW_SCRIPT,
        1,
        key,
        ttl_seconds,
    )
    current = int(result[0])
    ttl = int(result[1])
    if ttl <= 0:
        ttl = ttl_seconds

    allowed = current <= limit
    return RateLimitResult(
        allowed=allowed,
        limit=limit,
        remaining=max(0, limit - current),
        retry_after=0 if allowed else ttl,
    )
