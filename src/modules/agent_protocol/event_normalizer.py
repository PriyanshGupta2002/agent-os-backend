from datetime import datetime, timezone
from typing import Any

from modules.agent_protocol.schemas import (
    EventParams,
    ProtocolEvent,
)

from uuid import uuid4


def normalize_activity_event(
    event: dict[str, Any],
) -> ProtocolEvent:

    agent = event["agent"]
    status = event["status"]

    return ProtocolEvent(
        method="lifecycle",
        params=EventParams(
            namespace=[agent],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={
                "event": status,
                "graphName": agent,
            },
        ),
    )


def normalize_agent_activity_event(
    event: dict[str, Any],
    run_id: str,
) -> ProtocolEvent:
    activity_type = event["activity_type"]
    data: dict[str, Any] = {
        "type": activity_type,
        "run_id": run_id,
        "status": event["status"],
    }

    if activity_type in {"tool_start", "tool_end", "tool_error"}:
        data["tool_call_id"] = event["tool_call_id"]
        data["tool_name"] = event["tool_name"]
        provider = event.get("provider")
        if isinstance(provider, str) and provider:
            data["provider"] = provider

    return ProtocolEvent(
        method="activity",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data=data,
        ),
    )


def normalize_activity_end_event(
    status: str,
    run_id: str,
) -> ProtocolEvent:
    return ProtocolEvent(
        method="activity",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={
                "type": "activity_end",
                "run_id": run_id,
                "status": status,
            },
        ),
    )


def normalize_token_event(event: dict[str, Any]) -> ProtocolEvent:
    return ProtocolEvent(
        method="messages",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={
                "event": "content-block-delta",
                "index": 0,
                "delta": {
                    "type": "text-delta",
                    "text": event["content"],
                },
            },
        ),
    )


def create_message_id() -> str:
    return str(uuid4())


def normalize_message_start(message_id: str) -> ProtocolEvent:
    return ProtocolEvent(
        method="messages",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={
                "event": "message-start",
                "role": "ai",
                "id": message_id,
            },
        ),
    )


def normalize_content_block_start() -> ProtocolEvent:
    return ProtocolEvent(
        method="messages",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={
                "event": "content-block-start",
                "index": 0,
                "content": {
                    "type": "text",
                    "text": "",
                },
            },
        ),
    )


def normalize_content_block_finish(content: str) -> ProtocolEvent:
    return ProtocolEvent(
        method="messages",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={
                "event": "content-block-finish",
                "index": 0,
                "content": {
                    "type": "text",
                    "text": content,
                },
            },
        ),
    )


def normalize_message_finish() -> ProtocolEvent:
    return ProtocolEvent(
        method="messages",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data={"event": "message-finish"},
        ),
    )


def normalize_assistant_message(content: str) -> list[ProtocolEvent]:
    message_id = create_message_id()

    events = [
        normalize_message_start(message_id),
        normalize_content_block_start(),
    ]

    if content:
        events.append(normalize_token_event({"content": content}))

    events.extend(
        [
            normalize_content_block_finish(content),
            normalize_message_finish(),
        ]
    )

    return events


def normalize_run_lifecycle_event(
    status: str,
    error: str | None = None,
) -> ProtocolEvent:
    data = {
        "event": status,
        "graphName": "agentos-supervisor",
    }

    if error:
        data["error"] = error

    return ProtocolEvent(
        method="lifecycle",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data=data,
        ),
    )


def normalize_tool_approval_event(
    event_type: str,
    *,
    run_id: str,
    approval_id: str,
    conversation_id: str,
    provider: str,
    status: str | None = None,
    integration_name: str | None = None,
    tool_name: str | None = None,
    summary: str | None = None,
    arguments: dict[str, Any] | None = None,
    allowed_decisions: Any = None,
) -> ProtocolEvent:
    data: dict[str, Any] = {
        "type": event_type,
        "run_id": run_id,
        "approval_id": approval_id,
        "conversation_id": conversation_id,
        "status": status or event_type.removeprefix("approval_"),
    }

    if event_type == "approval_required":
        data.update(
            {
                "provider": provider,
                "tool_name": tool_name,
                "summary": summary,
                "arguments": arguments or {},
                "integration_name": integration_name,
                "allowed_decisions": list(allowed_decisions or ()),
            }
        )

    return ProtocolEvent(
        method="activity",
        params=EventParams(
            namespace=[],
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            data=data,
        ),
    )
