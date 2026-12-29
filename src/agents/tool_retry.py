"""Bounded retries for safe READ-only tool executions.

LangChain ships ``ToolRetryMiddleware``, but it retries every tool by default,
retries unclassified exceptions, and has no policy or Retry-After handling.
This middleware keeps the same AgentMiddleware contract while enforcing the
AgentOS tool policy: only READ tools are retried, WRITE/DENIED tools are never
retried, and only transient transport failures are retried.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import errno
import logging
import random
from typing import Any

import httpx2
from langchain.agents.middleware import AgentMiddleware
from langgraph.errors import GraphBubbleUp

from core.config import settings
from modules.integrations.errors import RetryableToolError
from modules.integrations.tool_policy import ToolPolicy, classify_tool

logger = logging.getLogger(__name__)

_TRANSIENT_ERRNO = frozenset(
    {
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
        errno.ETIMEDOUT,
        errno.EPIPE,
        errno.ENETUNREACH,
        errno.EHOSTUNREACH,
    }
)

_HTTPX_NETWORK_ERRORS: tuple[type[Exception], ...] = tuple(
    cls
    for cls in (
        getattr(httpx2, "NetworkError", None),
        getattr(httpx2, "RemoteProtocolError", None),
        getattr(httpx2, "ConnectError", None),
        getattr(httpx2, "ReadError", None),
        getattr(httpx2, "WriteError", None),
        getattr(httpx2, "ProxyError", None),
    )
    if isinstance(cls, type) and issubclass(cls, BaseException)
)


@dataclass(frozen=True)
class RetryDecision:
    category: str
    retry_after_seconds: float | None = None


def tool_policy_for(tool: Any) -> ToolPolicy:
    metadata = getattr(tool, "metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    return classify_tool(
        metadata.get("provider"),
        metadata.get("mcp_tool_name", getattr(tool, "name", None)),
    )


def _parse_retry_after(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())


def _exception_status_code(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _exception_retry_after(exc: Exception, status_code: int | None) -> float | None:
    retry_after = getattr(exc, "retry_after_seconds", None)
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    header_value = None
    try:
        header_value = headers.get("Retry-After")
        if header_value is None:
            header_value = headers.get("retry-after")
    except Exception:
        header_value = None
    if header_value is None and status_code != 429:
        return None
    return _parse_retry_after(header_value)


def classify_retryable_error(exc: Exception) -> RetryDecision | None:
    """Return retry reason for transient transport failures, else None."""
    if isinstance(exc, (GraphBubbleUp, asyncio.CancelledError)):
        return None
    if isinstance(exc, RetryableToolError):
        return RetryDecision(
            category=exc.category,
            retry_after_seconds=_exception_retry_after(exc, None),
        )
    if isinstance(exc, (PermissionError, FileNotFoundError)):
        return None

    if isinstance(exc, httpx2.TimeoutException):
        return RetryDecision(category="timeout")
    if isinstance(exc, _HTTPX_NETWORK_ERRORS):
        return RetryDecision(category="network_error")
    if isinstance(exc, httpx2.HTTPStatusError):
        status_code = _exception_status_code(exc)
        if status_code == 429:
            return RetryDecision(
                category="rate_limit",
                retry_after_seconds=_exception_retry_after(exc, status_code),
            )
        if status_code is not None and 500 <= status_code < 600:
            return RetryDecision(
                category="http_5xx",
                retry_after_seconds=_exception_retry_after(exc, status_code),
            )
        return None

    status_code = _exception_status_code(exc)
    if status_code is not None:
        if status_code == 429:
            return RetryDecision(
                category="rate_limit",
                retry_after_seconds=_exception_retry_after(exc, status_code),
            )
        if 500 <= status_code < 600:
            return RetryDecision(
                category="http_5xx",
                retry_after_seconds=_exception_retry_after(exc, status_code),
            )
        return None

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return RetryDecision(category="timeout")
    if isinstance(exc, (ConnectionError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
        return RetryDecision(category="connection_error")
    if isinstance(exc, OSError) and exc.errno in _TRANSIENT_ERRNO:
        return RetryDecision(category="network_error")
    return None


class ToolRetryMiddleware(AgentMiddleware):
    """Bounded exponential-backoff retries for READ-only tools."""

    def __init__(
        self,
        *,
        max_retries: int | None = None,
        initial_delay: float | None = None,
        max_delay: float | None = None,
        backoff_factor: float | None = None,
        jitter: bool | None = None,
        sleep=asyncio.sleep,
        random_source: random.Random | None = None,
    ) -> None:
        super().__init__()
        self.max_retries = (
            settings.tool_max_retries if max_retries is None else max_retries
        )
        self.initial_delay = (
            settings.tool_retry_initial_delay
            if initial_delay is None
            else initial_delay
        )
        self.max_delay = (
            settings.tool_retry_max_delay if max_delay is None else max_delay
        )
        self.backoff_factor = (
            settings.tool_retry_backoff_factor
            if backoff_factor is None
            else backoff_factor
        )
        self.jitter = settings.tool_retry_jitter if jitter is None else jitter
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.initial_delay < 0 or self.max_delay < 0:
            raise ValueError("retry delays must be >= 0")
        self._sleep = sleep
        self._random = random_source or random.Random()

    def compute_delay(
        self,
        retry_number: int,
        *,
        retry_after: float | None = None,
    ) -> float:
        base = min(
            self.max_delay,
            self.initial_delay * (self.backoff_factor ** retry_number),
        )
        if self.jitter and base > 0:
            base = max(0.0, base * self._random.uniform(0.75, 1.25))
            base = min(self.max_delay, base)
        if retry_after is not None:
            base = max(base, min(self.max_delay, retry_after))
        return base

    async def awrap_tool_call(self, request, handler):
        tool = getattr(request, "tool", None)
        if tool is None or tool_policy_for(tool) != ToolPolicy.READ:
            return await handler(request)

        tool_call = getattr(request, "tool_call", {}) or {}
        tool_name = str(tool_call.get("name") or getattr(tool, "name", "unknown"))
        metadata = getattr(tool, "metadata", None)
        metadata = metadata if isinstance(metadata, dict) else {}
        provider = str(metadata.get("provider") or "unknown")
        safe_tool_name = tool_name[:100]

        attempt = 0
        while True:
            attempt += 1
            try:
                result = await handler(request)
                if attempt > 1:
                    logger.info(
                        "tool.retry_succeeded tool=%r provider=%r attempts=%d total_retries=%d outcome=succeeded",
                        safe_tool_name,
                        provider,
                        attempt,
                        attempt - 1,
                    )
                return result
            except asyncio.CancelledError:
                raise
            except GraphBubbleUp:
                raise
            except Exception as exc:
                decision = classify_retryable_error(exc)
                if decision is None:
                    if attempt > 1:
                        logger.warning(
                            "tool.retry_stopped tool=%r provider=%r attempts=%d total_retries=%d reason=%s outcome=error",
                            safe_tool_name,
                            provider,
                            attempt,
                            attempt - 1,
                            "non_retryable_error",
                        )
                    raise

                if attempt > self.max_retries:
                    logger.warning(
                        "tool.retry_exhausted tool=%r provider=%r attempts=%d total_retries=%d reason=%s outcome=error",
                        safe_tool_name,
                        provider,
                        attempt,
                        attempt - 1,
                        decision.category,
                    )
                    raise

                if (
                    decision.retry_after_seconds is not None
                    and decision.retry_after_seconds > self.max_delay
                ):
                    logger.warning(
                        "tool.retry_skipped tool=%r provider=%r attempts=%d total_retries=%d reason=retry_after_exceeds_max_delay outcome=error",
                        safe_tool_name,
                        provider,
                        attempt,
                        attempt - 1,
                    )
                    raise

                delay = self.compute_delay(
                    attempt - 1,
                    retry_after=decision.retry_after_seconds,
                )
                logger.warning(
                    "tool.retry_scheduled tool=%r provider=%r attempt=%d total_retries=%d reason=%s delay_seconds=%.3f",
                    safe_tool_name,
                    provider,
                    attempt,
                    attempt,
                    decision.category,
                    delay,
                )
                if delay > 0:
                    await self._sleep(delay)
