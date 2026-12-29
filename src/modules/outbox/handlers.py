from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy import select

from db.session import AsyncSessionLocal
from modules.agent_protocol.event_normalizer import (
    normalize_activity_end_event,
    normalize_run_lifecycle_event,
)
from modules.agent_protocol.services import AgentProtocolService
from modules.integrations.service import complete_github_mcp_oauth
from modules.integrations.tool_cache import (
    cache_tool_definitions,
    invalidate_tool_definitions,
)
from modules.outbox.events import (
    GITHUB_OAUTH_COMPLETE_EVENT,
    INTEGRATION_TOOL_CACHE_INVALIDATE_EVENT,
    INTEGRATION_TOOL_CACHE_REFRESH_EVENT,
    RUN_CANCEL_EVENT,
    RUN_EXECUTE_EVENT,
    RUN_RESUME_EVENT,
    USAGE_EVENT,
)
from modules.outbox.protocol import (
    PROTOCOL_EVENT_TYPE,
    ProtocolEventPublisher,
    enqueue_protocol_event,
)
from modules.outbox.store import OutboxEventSnapshot
from modules.outbox.worker import OutboxDispatcher
from modules.runs.execution import (
    build_execution_payload,
    execution_kwargs_from_payload,
    payload_uuid as _payload_uuid,
)
from modules.runs.manager import RunManager, RunStatus
from modules.runs.models import Run, ToolApproval


async def _execute_payload(
    service: AgentProtocolService,
    payload: dict[str, Any],
) -> None:
    await service._execute(**execution_kwargs_from_payload(payload))


async def _enqueue_run_interrupted_events(
    db,
    *,
    run_id: UUID,
    thread_id: UUID,
) -> None:
    await enqueue_protocol_event(
        db,
        thread_id=str(thread_id),
        run_id=str(run_id),
        event=normalize_activity_end_event("interrupted", str(run_id)),
        dedupe_key=f"run.cancel:{run_id}:activity_end",
    )
    await enqueue_protocol_event(
        db,
        thread_id=str(thread_id),
        run_id=str(run_id),
        event=normalize_run_lifecycle_event("interrupted"),
        dedupe_key=f"run.cancel:{run_id}:lifecycle",
    )


async def _cancel_claimed_run(
    run_id: UUID,
    *,
    service: AgentProtocolService | None = None,
) -> None:
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Run).where(Run.id == run_id).with_for_update()
        )
        run = result.scalar_one_or_none()
        if run is None:
            raise ValueError("Run not found")
        if run.status in {
            RunStatus.CANCELLED.value,
            RunStatus.COMPLETED.value,
            RunStatus.FAILED.value,
        }:
            await db.rollback()
            return
        now = datetime.now(timezone.utc)
        approvals_result = await db.execute(
            select(ToolApproval)
            .where(
                ToolApproval.run_id == run_id,
                ToolApproval.status == "pending",
            )
            .with_for_update()
        )
        approvals = list(approvals_result.scalars().all())
        for approval in approvals:
            approval.status = "cancelled"
            approval.resolved_at = now
        run.status = RunStatus.CANCELLED.value
        run.finished_at = now
        run.execution_owner = None
        run.execution_lease_expires_at = None
        run.execution_heartbeat_at = None
        run.execution_payload = None
        if run.cancel_requested_at is None:
            run.cancel_requested_at = now
        await db.flush()
        if service is not None:
            for approval in approvals:
                await service._enqueue_approval_event(
                    db,
                    approval,
                    event_type="approval_cancelled",
                )
        await _enqueue_run_interrupted_events(
            db,
            run_id=run_id,
            thread_id=run.thread_id,
        )
        await db.commit()


async def handle_run_execute(
    event: OutboxEventSnapshot,
    *,
    service: AgentProtocolService,
    run_manager: RunManager,
) -> None:
    payload = event.payload
    run_id = _payload_uuid(payload, "run_id")
    thread_id = str(payload["thread_id"])
    message = payload["message"]
    user_id = _payload_uuid(payload, "user_id")
    request_id = payload.get("request_id")
    execution_payload = build_execution_payload(
        run_id=run_id,
        thread_id=thread_id,
        message=message,
        user_id=user_id,
        request_id=request_id,
    )

    claimed = await run_manager.claim_pending_run_for_execution(
        run_id,
        execution_payload=execution_payload,
    )
    if claimed is None:
        return
    if claimed.cancel_requested_at is not None:
        await _cancel_claimed_run(run_id, service=service)
        return

    await run_manager.schedule_started_run(
        run_id,
        lambda: _execute_payload(service, execution_payload),
        owner_id=claimed.execution_owner,
        attempt=claimed.execution_attempt,
    )


async def handle_run_resume(
    event: OutboxEventSnapshot,
    *,
    service: AgentProtocolService,
    run_manager: RunManager,
) -> None:
    payload = event.payload
    run_id = _payload_uuid(payload, "run_id")
    thread_id = str(payload["thread_id"])
    user_id = _payload_uuid(payload, "user_id")
    request_id = payload.get("request_id")
    message = payload.get("message", "")
    resume = payload["resume"]
    execution_payload = build_execution_payload(
        run_id=run_id,
        thread_id=thread_id,
        message=message,
        user_id=user_id,
        request_id=request_id,
        resume=resume,
    )

    claimed = await run_manager.claim_waiting_run_for_resume(
        run_id,
        execution_payload=execution_payload,
    )
    if claimed is None:
        return
    if claimed.cancel_requested_at is not None:
        await _cancel_claimed_run(run_id, service=service)
        return

    await run_manager.schedule_started_run(
        run_id,
        lambda: _execute_payload(service, execution_payload),
        owner_id=claimed.execution_owner,
        attempt=claimed.execution_attempt,
    )


async def handle_run_cancel(
    event: OutboxEventSnapshot,
    *,
    run_manager: RunManager,
    service: AgentProtocolService | None = None,
) -> None:
    payload = event.payload
    run_id = _payload_uuid(payload, "run_id")

    if run_manager.has_local_task(run_id):
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Run).where(Run.id == run_id).with_for_update()
            )
            run = result.scalar_one_or_none()
            if run is None:
                raise ValueError("Run not found")
            if run.status in {
                RunStatus.CANCELLED.value,
                RunStatus.COMPLETED.value,
                RunStatus.FAILED.value,
            }:
                await db.rollback()
                return
            if run.cancel_requested_at is None:
                run.cancel_requested_at = datetime.now(timezone.utc)
            await db.commit()
        if run_manager.signal_local_cancel(run_id):
            return

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Run).where(Run.id == run_id).with_for_update()
        )
        run = result.scalar_one_or_none()
        if run is None:
            raise ValueError("Run not found")
        if run.status in {
            RunStatus.CANCELLED.value,
            RunStatus.COMPLETED.value,
            RunStatus.FAILED.value,
        }:
            await db.rollback()
            return

        if (
            run.status == RunStatus.RUNNING.value
            and run_manager.has_local_task(run_id)
        ):
            if run.cancel_requested_at is None:
                run.cancel_requested_at = datetime.now(timezone.utc)
            await db.commit()
            run_manager.signal_local_cancel(run_id)
            return

        now = datetime.now(timezone.utc)
        approvals = []
        if run.status == RunStatus.WAITING_APPROVAL.value:
            approvals_result = await db.execute(
                select(ToolApproval)
                .where(
                    ToolApproval.run_id == run_id,
                    ToolApproval.status == "pending",
                )
                .with_for_update()
            )
            approvals = list(approvals_result.scalars().all())
            for approval in approvals:
                approval.status = "cancelled"
                approval.resolved_at = now

        if run.cancel_requested_at is None:
            run.cancel_requested_at = now
        run.status = RunStatus.CANCELLED.value
        run.finished_at = now
        run.execution_owner = None
        run.execution_lease_expires_at = None
        run.execution_heartbeat_at = None
        run.execution_payload = None
        await db.flush()

        if service is not None:
            for approval in approvals:
                await service._enqueue_approval_event(
                    db,
                    approval,
                    event_type="approval_cancelled",
                )
        await _enqueue_run_interrupted_events(
            db,
            run_id=run_id,
            thread_id=run.thread_id,
        )
        await db.commit()


async def handle_github_oauth_complete(
    event: OutboxEventSnapshot,
    *,
    redis: Redis | None = None,
) -> None:
    payload = event.payload
    await complete_github_mcp_oauth(
        user_id=_payload_uuid(payload, "user_id"),
        integration_id=_payload_uuid(payload, "integration_id"),
        attempt_id=_payload_uuid(payload, "attempt_id"),
        redis=redis,
    )


async def handle_integration_tool_cache_refresh(
    event: OutboxEventSnapshot,
    *,
    redis: Redis | None = None,
) -> None:
    if redis is None:
        return
    from mcp.types import Tool

    payload = event.payload
    tools = [Tool.model_validate(item) for item in payload.get("tools", [])]
    await cache_tool_definitions(
        redis,
        user_id=_payload_uuid(payload, "user_id"),
        integration_id=_payload_uuid(payload, "integration_id"),
        provider=payload["provider"],
        tools=tools,
    )


async def handle_integration_tool_cache_invalidate(
    event: OutboxEventSnapshot,
    *,
    redis: Redis | None = None,
) -> None:
    if redis is None:
        return
    payload = event.payload
    await invalidate_tool_definitions(
        redis,
        user_id=_payload_uuid(payload, "user_id"),
        integration_id=_payload_uuid(payload, "integration_id"),
        provider=payload["provider"],
    )


async def handle_usage_event(event: OutboxEventSnapshot) -> None:
    """Persist a usage event payload via LlmUsageEvent repository."""
    from modules.usage.services import persist_usage_event

    payload = event.payload
    await persist_usage_event(payload)


def build_outbox_dispatcher(
    *,
    agent_protocol_service: AgentProtocolService,
    run_manager: RunManager,
    event_broker,
    redis: Redis | None = None,
) -> OutboxDispatcher:
    dispatcher = OutboxDispatcher()
    publisher = ProtocolEventPublisher(event_broker)
    # Protocol events and run lifecycle commands share a lane so approval and
    # resume events retain sequence order. Slow GitHub OAuth orchestration and
    # Redis cache work are isolated in their own lanes.
    dispatcher.register(PROTOCOL_EVENT_TYPE, publisher, lane="runs")
    dispatcher.register(
        RUN_EXECUTE_EVENT,
        lambda event: handle_run_execute(
            event,
            service=agent_protocol_service,
            run_manager=run_manager,
        ),
        lane="runs",
    )
    dispatcher.register(
        RUN_RESUME_EVENT,
        lambda event: handle_run_resume(
            event,
            service=agent_protocol_service,
            run_manager=run_manager,
        ),
        lane="runs",
    )
    dispatcher.register(
        RUN_CANCEL_EVENT,
        lambda event: handle_run_cancel(
            event,
            run_manager=run_manager,
            service=agent_protocol_service,
        ),
        lane="runs",
    )
    dispatcher.register(
        GITHUB_OAUTH_COMPLETE_EVENT,
        lambda event: handle_github_oauth_complete(event, redis=redis),
        lane="github_oauth",
    )
    dispatcher.register(
        INTEGRATION_TOOL_CACHE_REFRESH_EVENT,
        lambda event: handle_integration_tool_cache_refresh(
            event,
            redis=redis,
        ),
        lane="integration_cache",
    )
    dispatcher.register(
        INTEGRATION_TOOL_CACHE_INVALIDATE_EVENT,
        lambda event: handle_integration_tool_cache_invalidate(
            event,
            redis=redis,
        ),
        lane="integration_cache",
    )
    dispatcher.register(USAGE_EVENT, handle_usage_event, lane="usage")
    return dispatcher
