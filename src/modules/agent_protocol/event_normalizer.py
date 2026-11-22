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
