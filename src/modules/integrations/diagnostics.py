from contextvars import ContextVar, Token
from dataclasses import dataclass
import logging
from logging import Logger

from modules.privacy.service import privacy_service


@dataclass(frozen=True)
class IntegrationRequestContext:
    request_id: str
    conversation_id: str


_request_context: ContextVar[IntegrationRequestContext | None] = ContextVar(
    "integration_request_context",
    default=None,
)


def set_integration_request_context(
    request_id: str,
    conversation_id: str,
) -> Token[IntegrationRequestContext | None]:
    return _request_context.set(
        IntegrationRequestContext(
            request_id=request_id,
            conversation_id=conversation_id,
        )
    )


def reset_integration_request_context(
    token: Token[IntegrationRequestContext | None],
) -> None:
    _request_context.reset(token)


def log_integration_operation(
    logger: Logger,
    *,
    operation: str,
    provider: str,
    mcp_discovery: bool,
    tool_execution: bool,
    integration_id: str | None = None,
    tool_name: str | None = None,
    outcome: str | None = None,
    error_type: str | None = None,
    level: int = logging.INFO,
    details: dict[str, object] | None = None,
) -> None:
    context = _request_context.get()
    extra = {
        "operation": operation,
        "request_id": context.request_id if context else None,
        "conversation_id": context.conversation_id if context else None,
        "integration_provider": provider,
        "mcp_discovery": mcp_discovery,
        "tool_execution": tool_execution,
        "integration_id": integration_id,
        "tool_name": tool_name,
        "outcome": outcome,
        "error_type": error_type,
    }
    if details:
        extra.update(details)
    extra = privacy_service.sanitize_log_payload(extra)

    logger.log(
        level,
        "integration_operation",
        extra=extra,
    )
