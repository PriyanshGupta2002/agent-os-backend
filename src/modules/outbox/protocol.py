from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from modules.agent_protocol.redis_broker import RedisEventBroker
from modules.agent_protocol.schemas import ProtocolEvent
from modules.outbox.store import OutboxEventSnapshot, enqueue_outbox_event

PROTOCOL_EVENT_TYPE = "agent.protocol_event"
DURABLE_APPROVAL_EVENT_TYPES = frozenset(
    {
        "approval_required",
        "approval_resolved",
        "approval_rejected",
        "approval_answered",
        "approval_expired",
        "approval_cancelled",
    }
)


def is_durable_protocol_event(event: ProtocolEvent) -> bool:
    data = event.params.data
    if event.method == "lifecycle" and not event.params.namespace:
        return True
    if event.method == "activity":
        event_type = data.get("type")
        return event_type == "activity_end" or (
            event_type in DURABLE_APPROVAL_EVENT_TYPES
        )
    return False


def build_protocol_outbox_payload(
    *,
    thread_id: str,
    run_id: str,
    event: ProtocolEvent,
    event_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    stable_event_id = event.event_id or event_id or str(uuid4())
    stable_event = event.model_copy(
        update={"event_id": stable_event_id}
    )
    return stable_event_id, {
        "thread_id": thread_id,
        "run_id": run_id,
        "event": stable_event.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
        ),
    }


async def enqueue_protocol_event(
    db: AsyncSession,
    *,
    thread_id: str,
    run_id: str,
    event: ProtocolEvent,
    event_id: str | None = None,
    dedupe_key: str | None = None,
    event_type: str = PROTOCOL_EVENT_TYPE,
) -> UUID | None:
    stable_event_id, payload = build_protocol_outbox_payload(
        thread_id=thread_id,
        run_id=run_id,
        event=event,
        event_id=event_id,
    )
    try:
        aggregate_id = UUID(str(run_id))
    except ValueError:
        aggregate_id = None
    return await enqueue_outbox_event(
        db,
        dedupe_key=(
            dedupe_key
            or f"protocol:{run_id}:{stable_event_id}"
        ),
        event_type=event_type,
        aggregate_type="run",
        aggregate_id=aggregate_id,
        payload=payload,
    )


class ProtocolEventPublisher:
    def __init__(self, broker: RedisEventBroker) -> None:
        self.broker = broker

    async def __call__(self, outbox_event: OutboxEventSnapshot) -> ProtocolEvent:
        payload = outbox_event.payload
        protocol_event = ProtocolEvent.model_validate(payload["event"])
        return await self.broker.publish(
            payload["thread_id"],
            protocol_event,
            payload["run_id"],
            event_id=protocol_event.event_id or str(outbox_event.id),
            dedupe_key=outbox_event.dedupe_key,
        )
