import asyncio
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from redis.asyncio import Redis
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from agents.guardrails import SECRET_PATTERN, ToolPolicy, tool_policy
from agents.supervisor import create_agent
from core.config import settings
from modules.integrations.tool_policy import allowed_decisions
from db.session import AsyncSessionLocal
from modules.agent_protocol.event_normalizer import (
    create_message_id,
    normalize_activity_end_event,
    normalize_activity_event,
    normalize_agent_activity_event,
    normalize_content_block_finish,
    normalize_content_block_start,
    normalize_message_finish,
    normalize_message_start,
    normalize_run_lifecycle_event,
    normalize_token_event,
    normalize_tool_approval_event,
)
from modules.agent_protocol.redis_broker import RedisEventBroker
from modules.agent_protocol.schemas import ProtocolEvent, ToolApprovalResponse
from modules.chat.services import save_message, stream_chat
from modules.integrations.diagnostics import (
    log_integration_operation,
    reset_integration_request_context,
    set_integration_request_context,
)
from modules.integrations.service import build_user_integration_tools
from modules.usage.services import enqueue_usage_event
from modules.runs.execution import build_execution_payload
from modules.runs.manager import RunManager, RunPaused, RunStatus
from modules.outbox.events import (
    RUN_CANCEL_EVENT,
    RUN_EXECUTE_EVENT,
    RUN_RESUME_EVENT,
    USAGE_EVENT,
)
from modules.outbox.protocol import (
    enqueue_protocol_event,
    is_durable_protocol_event,
)
from modules.outbox.store import enqueue_outbox_event
from modules.memory.service import UserMemoryService
from modules.privacy.conversation import get_conversation_trusted_names
from modules.privacy.schemas import PolicyContext
from modules.privacy.service import privacy_service
from modules.runs.models import Run, ToolApproval
from modules.chat.models import Message

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 20_000
MAX_APPROVAL_MESSAGE_CHARS = 4_000
RUN_TIMEOUT_SECONDS = 300
APPROVAL_TTL = timedelta(minutes=15)
APPROVAL_DECISIONS = frozenset({"approve", "reject", "respond"})
SENSITIVE_ARGUMENT_KEY = re.compile(
    r"(?i)(authorization|password|secret|token|credential|api[_-]?key|private[_-]?key)"
)
TOOL_SUMMARIES = {
    ("github", "add_issue_comment"): "Add a comment to a GitHub issue",
    ("github", "create_branch"): "Create a GitHub branch",
    ("github", "create_issue"): "Create a GitHub issue",
    ("github", "create_pull_request"): "Create a GitHub pull request",
    ("github", "create_release"): "Create a GitHub release",
    ("github", "create_repository"): "Create a GitHub repository",
    ("github", "create_or_update_file"): "Create or update a file in a GitHub repository",
    ("github", "delete_branch"): "Delete a GitHub branch",
    ("github", "delete_file"): "Delete a file from a GitHub repository",
    ("github", "merge_pull_request"): "Merge a GitHub pull request",
    ("github", "push_files"): "Push files to a GitHub repository",
    ("github", "update_issue"): "Update a GitHub issue",
    ("github", "update_pull_request"): "Update a GitHub pull request",
    ("github", "update_release"): "Update a GitHub release",
}


_APPROVAL_PRIVACY_CONTEXT = PolicyContext(
    source="approval_ui",
    destination="approval_ui",
)


def sanitize_approval_arguments(
    value: Any,
    *,
    key: str | None = None,
    depth: int = 0,
) -> Any:
    if key is not None and SENSITIVE_ARGUMENT_KEY.search(key):
        return "[REDACTED]"
    if depth > 6:
        return "[truncated]"
    if isinstance(value, dict):
        return {
            str(child_key): sanitize_approval_arguments(
                child_value,
                key=str(child_key),
                depth=depth + 1,
            )
            for child_key, child_value in list(value.items())[:50]
        }
    if isinstance(value, list):
        return [
            sanitize_approval_arguments(item, depth=depth + 1)
            for item in value[:50]
        ]
    if isinstance(value, str):
        text = SECRET_PATTERN.sub("[REDACTED]", value)
        protected = privacy_service.protect_text(
            text,
            context=_APPROVAL_PRIVACY_CONTEXT,
            log=False,
            fail_closed=True,
        )
        return protected.text[:1000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return "[unsupported value]"


def summarize_tool(provider: str, tool_name: str) -> str:
    return TOOL_SUMMARIES.get(
        (provider.casefold(), tool_name.casefold()),
        f"Run {tool_name} using {provider}",
    )


def _approval_snapshot(approval: ToolApproval) -> dict[str, Any]:
    # Capture plain values while the session/transaction is active. A later
    # rollback expires all ORM state in the session (expire_on_commit=False
    # only covers commit), and expired attributes cannot be lazily loaded
    # from async code without a greenlet (MissingGreenlet).
    return {
        "id": approval.id,
        "run_id": approval.run_id,
        "conversation_id": approval.conversation_id,
        "interrupt_id": approval.interrupt_id,
        "tool_call_id": approval.tool_call_id,
        "tool_alias": approval.tool_alias,
        "provider": approval.provider,
        "integration_name": approval.integration_name,
        "tool_name": approval.tool_name,
        "summary": approval.summary,
        "arguments": approval.arguments,
        "status": approval.status,
        "created_at": approval.created_at,
        "expires_at": approval.expires_at,
    }


def _approval_response_from_snapshot(
    snapshot: dict[str, Any],
) -> ToolApprovalResponse:
    return ToolApprovalResponse(
        approval_id=snapshot["id"],
        run_id=snapshot["run_id"],
        conversation_id=snapshot["conversation_id"],
        provider=snapshot["provider"],
        integration_name=snapshot["integration_name"],
        tool_name=snapshot["tool_name"],
        summary=snapshot["summary"],
        arguments=sanitize_approval_arguments(snapshot["arguments"]),
        allowed_decisions=list(
            allowed_decisions(snapshot["provider"], snapshot["tool_name"])
        ),
        status=snapshot["status"],
        created_at=snapshot["created_at"],
        expires_at=snapshot["expires_at"],
    )


def approval_response(approval: ToolApproval) -> ToolApprovalResponse:
    return _approval_response_from_snapshot(_approval_snapshot(approval))


class AgentProtocolService:
    def __init__(
        self,
        agent: Any,
        run_manager: RunManager,
        event_broker: RedisEventBroker,
        checkpointer: Any = None,
        redis: Redis | None = None,
        outbox_enabled: bool = False,
        store: Any = None,
    ):
        self.agent = agent
        self.run_manager = run_manager
        self.event_broker = event_broker
        self.checkpointer = checkpointer
        self.redis = redis
        self.outbox_enabled = outbox_enabled
        self.store = store
        self.memory = UserMemoryService(store)

    def _build_approval_protocol_event(
        self,
        approval: ToolApproval,
        *,
        event_type: str,
    ) -> ProtocolEvent:
        status = {
            "approval_required": "pending",
            "approval_resolved": "approved",
            "approval_answered": "answered",
            "approval_rejected": "rejected",
            "approval_expired": "expired",
            "approval_cancelled": "cancelled",
        }[event_type]
        return normalize_tool_approval_event(
            event_type,
            run_id=str(approval.run_id),
            approval_id=str(approval.id),
            conversation_id=str(approval.conversation_id),
            provider=approval.provider,
            status=status,
            integration_name=approval.integration_name,
            tool_name=approval.tool_name,
            summary=approval.summary,
            arguments=sanitize_approval_arguments(approval.arguments),
            allowed_decisions=allowed_decisions(
                approval.provider,
                approval.tool_name,
            ),
        )

    async def _enqueue_approval_event(
        self,
        db: AsyncSession,
        approval: ToolApproval,
        *,
        event_type: str,
    ) -> ProtocolEvent:
        event = self._build_approval_protocol_event(
            approval,
            event_type=event_type,
        )
        event_id = event.event_id or str(uuid4())
        stable_event = event.model_copy(update={"event_id": event_id})
        await enqueue_protocol_event(
            db,
            thread_id=str(approval.conversation_id),
            run_id=str(approval.run_id),
            event=stable_event,
            event_id=event_id,
            dedupe_key=f"approval:{approval.id}:{event_type}",
        )
        return stable_event

    async def _publish_live_event(
        self,
        thread_id: str,
        event: ProtocolEvent,
        run_id: str,
    ) -> bool:
        try:
            await self.event_broker.publish(thread_id, event, run_id)
            return True
        except Exception as exc:
            logger.warning(
                "agent.event.live_publish_failed run_id=%s error_type=%s",
                run_id,
                type(exc).__name__,
            )
            return False

    async def _emit_event(
        self,
        thread_id: str,
        event: ProtocolEvent,
        run_id: str,
        *,
        dedupe_key: str | None = None,
    ) -> None:
        if not self.outbox_enabled or not is_durable_protocol_event(event):
            await self.event_broker.publish(thread_id, event, run_id)
            return
        event_id = event.event_id or str(uuid4())
        stable_event = event.model_copy(update={"event_id": event_id})
        resolved_dedupe_key = dedupe_key or f"protocol:{run_id}:{event_id}"
        async with AsyncSessionLocal() as db:
            await enqueue_protocol_event(
                db,
                thread_id=thread_id,
                run_id=run_id,
                event=stable_event,
                event_id=event_id,
                dedupe_key=resolved_dedupe_key,
            )
            await db.commit()
        # Write through immediately so control events stay in the same logical
        # order as directly published token/tool events. The outbox retry with
        # the same event_id is deduplicated by the broker.
        await self._publish_live_event(thread_id, stable_event, run_id)

    async def start_run(
        self,
        thread_id: str,
        input_data: dict[str, Any],
        user_id: UUID,
        request_id: str | None = None,
        *,
        db: AsyncSession | None = None,
        commit: bool = True,
    ) -> UUID:
        messages = input_data.get("messages", [])
        if not messages:
            raise ValueError("Input must contain at least one message")

        message = messages[-1]["content"]
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message content must be a non-empty string")
        if len(message) > MAX_INPUT_CHARS:
            raise ValueError(f"Message exceeds {MAX_INPUT_CHARS} characters")

        effective_request_id = request_id or str(uuid4())
        if db is None:
            run = await self.run_manager.create_run(UUID(thread_id))
            execution_payload = build_execution_payload(
                run_id=run.id,
                thread_id=thread_id,
                message=message,
                user_id=user_id,
                request_id=effective_request_id,
            )
            await self.run_manager.execute_run(
                run.id,
                lambda: self._execute(
                    run_id=run.id,
                    thread_id=thread_id,
                    message=message,
                    user_id=user_id,
                    request_id=effective_request_id,
                ),
                execution_payload=execution_payload,
            )
            return run.id

        run = await self.run_manager.create_run(
            UUID(thread_id),
            db=db,
            commit=False,
        )
        await enqueue_outbox_event(
            db,
            dedupe_key=f"run.execute:{run.id}",
            event_type=RUN_EXECUTE_EVENT,
            aggregate_type="run",
            aggregate_id=run.id,
            payload={
                "run_id": str(run.id),
                "thread_id": thread_id,
                "message": message,
                "user_id": str(user_id),
                "request_id": effective_request_id,
            },
        )
        if commit:
            await db.commit()
        return run.id

    async def _build_agent(self, user_id: UUID, *, query: str | None = None):
        async with AsyncSessionLocal() as db:
            log_integration_operation(
                logger,
                operation="agent.integration_tools.build",
                provider="all",
                mcp_discovery=False,
                tool_execution=False,
                outcome="started",
            )
            try:
                tools = await build_user_integration_tools(
                    db=db,
                    user_id=user_id,
                    redis=self.redis,
                )
            except Exception as exc:
                log_integration_operation(
                    logger,
                    operation="agent.integration_tools.build",
                    provider="all",
                    mcp_discovery=False,
                    tool_execution=False,
                    outcome="failed",
                    error_type=type(exc).__name__,
                )
                raise

        log_integration_operation(
            logger,
            operation="agent.integration_tools.build",
            provider="all",
            mcp_discovery=False,
            tool_execution=False,
            outcome="succeeded",
        )
        memory_context = ""
        if self.store is not None:
            try:
                memory_context = await self.memory.build_prompt_context(
                    user_id=user_id,
                    query=query or "",
                )
            except Exception as exc:
                logger.warning(
                    "agent.memory.retrieval_failed error_type=%s",
                    type(exc).__name__,
                )
        agent = create_agent(
            checkpointer=self.checkpointer,
            tools=tools,
            query=query,
            memory_context=memory_context,
            store=self.store,
        )
        return agent, tools

    async def _pending_interrupts(
        self,
        agent: Any,
        thread_id: str,
        tools: list[Any],
    ) -> list[tuple[Any, dict[str, Any], Any]]:
        if not callable(getattr(agent, "aget_state", None)):
            raise RuntimeError("The agent does not expose checkpoint state")

        snapshot = await agent.aget_state(
            {"configurable": {"thread_id": thread_id}}
        )
        tool_by_alias = {tool.name: tool for tool in tools}
        pending: list[tuple[Any, dict[str, Any], Any]] = []

        for task in snapshot.tasks:
            for interrupt in task.interrupts:
                value = interrupt.value
                if (
                    not isinstance(value, dict)
                    or value.get("type") != "tool_approval"
                    or not isinstance(value.get("name"), str)
                    or not isinstance(value.get("args"), dict)
                    or not isinstance(value.get("tool_call_id"), str)
                ):
                    raise RuntimeError("LangGraph returned an invalid approval interrupt")

                tool = tool_by_alias.get(value["name"])
                if tool is None or tool_policy(tool) != ToolPolicy.WRITE:
                    raise RuntimeError(
                        "A pending interrupt does not match an explicitly approved write tool"
                    )

                pending.append((interrupt, value, tool))
        return pending

    async def _persist_pending_approvals(
        self,
        *,
        run_id: UUID,
        thread_id: str,
        user_id: UUID,
        pending_interrupts: list[tuple[Any, dict[str, Any], Any]],
    ) -> list[ToolApproval]:
        now = datetime.now(timezone.utc)
        created: list[ToolApproval] = []
        created_events: list[ProtocolEvent] = []
        active: list[ToolApproval] = []
        async with AsyncSessionLocal() as db:
            for interrupt, value, tool in pending_interrupts:
                existing_result = await db.execute(
                    select(ToolApproval).where(
                        ToolApproval.run_id == run_id,
                        ToolApproval.interrupt_id == interrupt.id,
                    )
                )
                approval = existing_result.scalar_one_or_none()
                if approval is not None:
                    if approval.status == "pending" and approval.expires_at <= now:
                        approval.status = "expired"
                        approval.resolved_at = now
                    elif approval.status == "pending":
                        active.append(approval)
                    continue

                metadata = tool.metadata or {}
                provider = metadata.get("provider")
                tool_name = metadata.get("mcp_tool_name")
                if not isinstance(provider, str) or not isinstance(tool_name, str):
                    raise RuntimeError("Write tool is missing its reviewed identity")

                integration_id_value = metadata.get("integration_id")
                try:
                    integration_id = (
                        UUID(integration_id_value)
                        if isinstance(integration_id_value, str)
                        else None
                    )
                except ValueError:
                    integration_id = None

                approval = ToolApproval(
                    run_id=run_id,
                    conversation_id=UUID(thread_id),
                    user_id=user_id,
                    interrupt_id=interrupt.id,
                    tool_call_id=value["tool_call_id"],
                    provider=provider,
                    integration_id=integration_id,
                    integration_name=(
                        metadata.get("integration_name")
                        if isinstance(metadata.get("integration_name"), str)
                        else None
                    ),
                    tool_alias=value["name"],
                    tool_name=tool_name,
                    arguments=value["args"],
                    summary=summarize_tool(provider, tool_name),
                    status="pending",
                    expires_at=now + APPROVAL_TTL,
                )
                db.add(approval)
                await db.flush()
                created.append(approval)
                active.append(approval)

            if active:
                await db.execute(
                    update(Run)
                    .where(
                        Run.id == run_id,
                        Run.status.in_(
                            [
                                RunStatus.RUNNING.value,
                                RunStatus.WAITING_APPROVAL.value,
                            ]
                        ),
                    )
                    .values(status=RunStatus.WAITING_APPROVAL.value)
                )
            if self.outbox_enabled:
                for approval in created:
                    created_events.append(
                        await self._enqueue_approval_event(
                            db,
                            approval,
                            event_type="approval_required",
                        )
                    )
            await db.commit()

        if self.outbox_enabled:
            for event in created_events:
                await self._publish_live_event(
                    thread_id,
                    event,
                    str(run_id),
                )
        else:
            for approval in created:
                await self._publish_approval_event(
                    thread_id,
                    approval,
                    event_type="approval_required",
                )

        return active

    async def _publish_approval_event(
        self,
        thread_id: str,
        approval: ToolApproval,
        *,
        event_type: str,
    ) -> None:
        event = self._build_approval_protocol_event(
            approval,
            event_type=event_type,
        )
        try:
            if self.outbox_enabled:
                await self._emit_event(
                    thread_id,
                    event,
                    str(approval.run_id),
                    dedupe_key=f"approval:{approval.id}:{event_type}",
                )
            else:
                await self.event_broker.publish(
                    thread_id,
                    event,
                    str(approval.run_id),
                )
        except Exception as exc:
            logger.error(
                "agent.approval.event_publish_failed approval_id=%s error_type=%s",
                approval.id,
                type(exc).__name__,
            )

    async def _set_partial_response(self, run_id: UUID, content: str) -> str:
        async with AsyncSessionLocal() as db:
            run = await db.get(Run, run_id)
            if run is None:
                raise ValueError("Run not found")
            full_content = (run.partial_response or "") + content
            run.partial_response = full_content
            await db.commit()
        return full_content

    def _is_locally_cancelled(self, run_id: UUID) -> bool:
        checker = getattr(
            self.run_manager,
            "is_locally_cancel_requested",
            None,
        )
        if checker is None:
            return False
        return bool(checker(run_id))

    async def _ensure_not_cancelled(self, run_id: UUID) -> None:
        if self._is_locally_cancelled(run_id):
            raise asyncio.CancelledError()
        checker = getattr(self.run_manager, "is_cancel_requested", None)
        if checker is None:
            return
        try:
            cancelled = await checker(run_id)
        except TypeError:
            return
        if cancelled:
            raise asyncio.CancelledError()

    def signal_local_cancel(self, run_id: UUID) -> bool:
        signal = getattr(self.run_manager, "signal_local_cancel", None)
        if signal is None:
            return False
        return bool(signal(run_id))

    async def _extract_long_term_memory(
        self,
        *,
        thread_id: str,
        user_id: UUID,
        user_message: str,
        assistant_message: str,
    ) -> None:
        if self.store is None:
            return
        user_text = user_message
        if not user_text.strip():
            try:
                async with AsyncSessionLocal() as db:
                    result = await db.execute(
                        select(Message.content)
                        .where(
                            Message.conversation_id == UUID(thread_id),
                            Message.role == "user",
                        )
                        .order_by(Message.created_at.desc())
                        .limit(1)
                    )
                    latest = result.scalar_one_or_none()
                    if isinstance(latest, str):
                        user_text = latest
            except Exception as exc:
                logger.warning(
                    "agent.memory.user_message_lookup_failed error_type=%s",
                    type(exc).__name__,
                )
        try:
            await self.memory.extract_and_store(
                user_id,
                thread_id=thread_id,
                user_message=user_text,
                assistant_message=assistant_message,
            )
        except Exception as exc:
            logger.warning(
                "agent.memory.extraction_failed error_type=%s",
                type(exc).__name__,
            )

    async def _execute(
        self,
        *,
        run_id: UUID,
        thread_id: str,
        message: str,
        user_id: UUID,
        request_id: str | None = None,
        resume: dict[str, Any] | None = None,
    ) -> None:
        diagnostic_context = set_integration_request_context(
            request_id or str(run_id),
            thread_id,
        )

        try:
            await self._ensure_not_cancelled(run_id)
            if resume is None and message:
                privacy_service.inspect_user_input(message)
            agent, tools = await self._build_agent(user_id, query=message)
            await self._ensure_not_cancelled(run_id)
            if resume is None:
                async with AsyncSessionLocal() as db:
                    await save_message(
                        db=db,
                        conversation_id=UUID(thread_id),
                        role="user",
                        content=message,
                    )
                await self._emit_event(
                    thread_id,
                    normalize_message_start(create_message_id()),
                    str(run_id),
                )
                await self._emit_event(
                    thread_id,
                    normalize_content_block_start(),
                    str(run_id),
                )

            trusted_names = await get_conversation_trusted_names(
                agent,
                thread_id,
                message,
            )
            content_chunks: list[str] = []
            last_cancel_check = time.monotonic()
            async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
                async for event in stream_chat(
                    agent=agent,
                    message=message,
                    thread_id=thread_id,
                    resume=resume,
                ):
                    if event["type"] == "activity":
                        protocol_event = normalize_activity_event(event)
                    elif event["type"] == "agent_activity":
                        protocol_event = normalize_agent_activity_event(
                            event,
                            run_id=str(run_id),
                        )
                    elif event["type"] == "token":
                        protected_content = privacy_service.redact_assistant_chunk(
                            event["content"],
                            trusted_names=trusted_names,
                        )
                        content_chunks.append(protected_content)
                        protocol_event = normalize_token_event(
                            {**event, "content": protected_content}
                        )
                    elif event["type"] == "done":
                        continue
                    elif event["type"] == "usage":
                        # Persist usage event via outbox for exactly-once delivery.
                        # Data comes from extract_usage_payload in stream_chat.
                        usage_payload = dict(event)
                        invocation_id = usage_payload.get("invocation_id") or str(uuid4())
                        async with AsyncSessionLocal() as usage_db:
                            await enqueue_usage_event(
                                db=usage_db,
                                dedupe_key=f"usage:{invocation_id}",
                                event_type=USAGE_EVENT,
                                aggregate_type="llm_usage",
                                aggregate_id=user_id,
                                payload={
                                    "invocation_id": invocation_id,
                                    "run_id": str(run_id),
                                    "user_id": str(user_id),
                                    "conversation_id": str(thread_id),
                                    "provider": usage_payload.get("provider") or "openrouter",
                                    "model": usage_payload.get("model") or "unknown",
                                    "usage_source": usage_payload.get("usage_source") or "api_response",
                                    "usage_metadata": usage_payload.get("usage_metadata") or {},
                                    "recorded_at": usage_payload.get("recorded_at"),
                                },
                            )
                            await usage_db.commit()
                        await self._ensure_not_cancelled(run_id)
                        last_cancel_check = time.monotonic()
                        continue
                    else:
                        continue

                    if self._is_locally_cancelled(run_id):
                        raise asyncio.CancelledError()
                    if (
                        time.monotonic() - last_cancel_check
                        >= settings.run_cancel_poll_interval_seconds
                    ):
                        await self._ensure_not_cancelled(run_id)
                        last_cancel_check = time.monotonic()
                    await self._emit_event(
                        thread_id,
                        protocol_event,
                        str(run_id),
                    )

            await self._ensure_not_cancelled(run_id)
            pending = await self._pending_interrupts(agent, thread_id, tools)
            new_content = "".join(content_chunks)
            if pending:
                active_approvals = await self._persist_pending_approvals(
                    run_id=run_id,
                    thread_id=thread_id,
                    user_id=user_id,
                    pending_interrupts=pending,
                )
                if active_approvals:
                    await self._set_partial_response(run_id, new_content)
                    await self._emit_event(
                        thread_id,
                        normalize_run_lifecycle_event(
                            "waiting_approval",
                        ),
                        str(run_id),
                    )
                    raise RunPaused()

            partial = await self.run_manager.get_run(run_id)
            full_content = (
                (partial.partial_response or "") if partial else ""
            ) + new_content
            full_content = privacy_service.protect_assistant_response(
                full_content,
                trusted_names=trusted_names,
            ).text
            async with AsyncSessionLocal() as db:
                await save_message(
                    db=db,
                    conversation_id=UUID(thread_id),
                    role="assistant",
                    content=full_content,
                    run_id=run_id,
                )
                run = await db.get(Run, run_id)
                if run is not None:
                    run.partial_response = None
                    await db.commit()

            await self._extract_long_term_memory(
                thread_id=thread_id,
                user_id=user_id,
                user_message=message,
                assistant_message=full_content,
            )

            await self._emit_event(
                thread_id,
                normalize_content_block_finish(full_content),
                str(run_id),
            )
            await self._emit_event(
                thread_id,
                normalize_message_finish(),
                str(run_id),
            )
            await self._emit_event(
                thread_id,
                normalize_activity_end_event("completed", str(run_id)),
                str(run_id),
            )
            await self._emit_event(
                thread_id,
                normalize_run_lifecycle_event("completed"),
                str(run_id),
            )

        except RunPaused:
            raise
        except asyncio.CancelledError:
            should_emit = getattr(
                self.run_manager,
                "should_emit_interrupted",
                None,
            )
            if should_emit is None or should_emit(run_id):
                await self._emit_event(
                    thread_id,
                    normalize_activity_end_event("interrupted", str(run_id)),
                    str(run_id),
                    dedupe_key=f"run.cancel:{run_id}:activity_end",
                )
                await self._emit_event(
                    thread_id,
                    normalize_run_lifecycle_event("interrupted"),
                    str(run_id),
                    dedupe_key=f"run.cancel:{run_id}:lifecycle",
                )
            raise
        except Exception as exc:
            logger.error(
                "agent.run.failed run_id=%s error_type=%s",
                run_id,
                type(exc).__name__,
            )
            await self._emit_event(
                thread_id,
                normalize_activity_end_event("failed", str(run_id)),
                str(run_id),
            )
            await self._emit_event(
                thread_id,
                normalize_run_lifecycle_event(
                    "failed",
                    error="The run failed. Please try again.",
                ),
                str(run_id),
            )
            raise
        finally:
            reset_integration_request_context(diagnostic_context)

    async def list_approvals(
        self,
        *,
        thread_id: UUID,
        run_id: UUID,
        user_id: UUID,
    ) -> list[ToolApprovalResponse]:
        run = await self.run_manager.get_run(run_id)
        if run is None or run.thread_id != thread_id:
            raise ValueError("Run not found")

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(ToolApproval)
                .where(
                    ToolApproval.run_id == run_id,
                    ToolApproval.conversation_id == thread_id,
                    ToolApproval.user_id == user_id,
                )
                .order_by(ToolApproval.created_at.asc())
            )
            approvals = list(result.scalars().all())

        expired = [
            approval
            for approval in approvals
            if approval.status == "pending"
            and approval.expires_at <= datetime.now(timezone.utc)
        ]
        if expired:
            now = datetime.now(timezone.utc)
            async with AsyncSessionLocal() as db:
                for approval in expired:
                    result = await db.execute(
                        select(ToolApproval)
                        .where(ToolApproval.id == approval.id)
                        .execution_options(populate_existing=True)
                    )
                    current = result.scalar_one_or_none()
                    if current is not None and current.status == "pending":
                        current.status = "expired"
                        current.resolved_at = now
                        approval.status = "expired"
                        approval.resolved_at = now
                await db.commit()
            for approval in expired:
                await self._publish_approval_event(
                    str(thread_id),
                    approval,
                    event_type="approval_expired",
                )

        return [approval_response(approval) for approval in approvals]

    async def resolve_approval(
        self,
        *,
        thread_id: UUID,
        run_id: UUID,
        approval_id: UUID,
        user_id: UUID,
        decision: str,
        message: str | None = None,
        db: AsyncSession | None = None,
        commit: bool = True,
    ) -> ToolApprovalResponse:
        if decision not in APPROVAL_DECISIONS:
            raise ValueError("Invalid approval decision")

        cleaned_message = message.strip() if isinstance(message, str) else ""
        if decision == "respond" and not cleaned_message:
            raise ValueError("An answer is required")
        if len(cleaned_message) > MAX_APPROVAL_MESSAGE_CHARS:
            raise ValueError("The approval message is too long")

        run = await self.run_manager.get_run(run_id)
        if run is None or run.thread_id != thread_id:
            raise ValueError("Run not found")

        resolved_for_decision = {
            "approve": "approved",
            "reject": "rejected",
            "respond": "answered",
        }[decision]

        async def _validate_approval(
            session: AsyncSession,
        ) -> tuple[bool, dict[str, Any]]:
            result = await session.execute(
                select(ToolApproval)
                .where(ToolApproval.id == approval_id)
                .execution_options(populate_existing=True)
            )
            approval = result.scalar_one_or_none()
            if (
                approval is None
                or approval.run_id != run_id
                or approval.conversation_id != thread_id
                or approval.user_id != user_id
            ):
                raise ValueError("Approval not found")
            if decision not in allowed_decisions(approval.provider, approval.tool_name):
                raise ValueError("This decision is not allowed for this tool")
            if approval.status == resolved_for_decision:
                return True, _approval_snapshot(approval)
            if approval.status != "pending":
                raise ValueError("Approval is no longer pending")
            return False, _approval_snapshot(approval)

        if db is None:
            async with AsyncSessionLocal() as lookup_db:
                already_resolved, approval_snapshot = await _validate_approval(
                    lookup_db
                )
        else:
            # Validate inside a savepoint and roll back only to it. The
            # caller owns the outer transaction (the idempotency HTTP layer
            # inserts its claim row in it before calling us), so a full
            # rollback would discard that uncommitted work and idempotency
            # completion would then update zero rows. The snapshot holds
            # plain values, so expiring ORM state here is safe.
            validation_savepoint = await db.begin_nested()
            try:
                already_resolved, approval_snapshot = await _validate_approval(
                    db
                )
            finally:
                await validation_savepoint.rollback()
        if already_resolved:
            return _approval_response_from_snapshot(approval_snapshot)

        agent, _ = await self._build_agent(user_id)
        snapshot = await agent.aget_state(
            {"configurable": {"thread_id": str(thread_id)}}
        )
        matching_interrupt = next(
            (
                interrupt
                for task in snapshot.tasks
                for interrupt in task.interrupts
                if interrupt.id == approval_snapshot["interrupt_id"]
            ),
            None,
        )
        if (
            matching_interrupt is None
            or not isinstance(matching_interrupt.value, dict)
            or matching_interrupt.value.get("tool_call_id")
            != approval_snapshot["tool_call_id"]
            or matching_interrupt.value.get("name") != approval_snapshot["tool_alias"]
            or matching_interrupt.value.get("args") != approval_snapshot["arguments"]
        ):
            raise ValueError("Approval is stale or no longer matches the paused tool call")

        now = datetime.now(timezone.utc)
        expired = approval_snapshot["expires_at"] <= now
        if expired:
            resolved_status = "expired"
            resume_decision: dict[str, Any] = {
                "type": "reject",
                "message": "The approval request expired before a decision was made.",
            }
        elif decision == "respond":
            resolved_status = "answered"
            resume_decision = {"type": "respond", "message": cleaned_message}
        elif decision == "reject":
            resolved_status = "rejected"
            resume_decision = {"type": "reject"}
            if cleaned_message:
                resume_decision["message"] = cleaned_message
        else:
            resolved_status = "approved"
            resume_decision = {"type": "approve"}

        interrupt_id = approval_snapshot["interrupt_id"]
        event_type = (
            "approval_expired"
            if expired
            else "approval_answered"
            if decision == "respond"
            else "approval_resolved"
            if decision == "approve"
            else "approval_rejected"
        )

        async def _lock_and_resolve(
            session: AsyncSession,
            *,
            transactional: bool,
        ) -> tuple[ToolApproval, bool]:
            nonlocal resolved_status, event_type, resume_decision
            locked_approval_result = await session.execute(
                select(ToolApproval)
                .where(
                    ToolApproval.id == approval_id,
                    ToolApproval.run_id == run_id,
                    ToolApproval.conversation_id == thread_id,
                    ToolApproval.user_id == user_id,
                )
                .with_for_update()
            )
            locked_approval = locked_approval_result.scalar_one_or_none()
            if locked_approval is None:
                raise ValueError("Approval not found")
            if (
                locked_approval.interrupt_id != approval_snapshot["interrupt_id"]
                or locked_approval.tool_call_id != approval_snapshot["tool_call_id"]
                or locked_approval.tool_alias != approval_snapshot["tool_alias"]
                or locked_approval.arguments != approval_snapshot["arguments"]
            ):
                raise ValueError("Approval is stale or no longer matches the paused tool call")
            if locked_approval.status != "pending":
                if locked_approval.status == resolved_status:
                    return locked_approval, True
                raise ValueError("Approval is no longer pending")

            locked_run_result = await session.execute(
                select(Run)
                .where(Run.id == run_id, Run.thread_id == thread_id)
                .with_for_update()
            )
            locked_run = locked_run_result.scalar_one_or_none()
            if locked_run is None:
                raise ValueError("Run not found")
            if locked_run.status != RunStatus.WAITING_APPROVAL.value:
                raise ValueError("Run is not waiting for approval")

            lock_now = datetime.now(timezone.utc)
            if locked_approval.expires_at <= lock_now:
                if locked_approval.status == "pending":
                    resolved_status = "expired"
                    event_type = "approval_expired"
                    resume_decision = {
                        "type": "reject",
                        "message": "The approval request expired before a decision was made.",
                    }

            locked_approval.status = resolved_status
            locked_approval.resolved_at = now
            if transactional:
                await session.flush()
                await self._enqueue_approval_event(
                    session,
                    locked_approval,
                    event_type=event_type,
                )
                await enqueue_outbox_event(
                    session,
                    dedupe_key=f"run.resume:{run_id}:{approval_id}",
                    event_type=RUN_RESUME_EVENT,
                    aggregate_type="run",
                    aggregate_id=run_id,
                    payload={
                        "run_id": str(run_id),
                        "thread_id": str(thread_id),
                        "message": "",
                        "user_id": str(user_id),
                        "request_id": str(uuid4()),
                        "resume": {interrupt_id: resume_decision},
                    },
                )
            return locked_approval, False

        if db is None:
            async with AsyncSessionLocal() as legacy_db:
                locked_approval, already_resolved = await _lock_and_resolve(
                    legacy_db,
                    transactional=False,
                )
                if already_resolved:
                    return approval_response(locked_approval)
                await legacy_db.commit()

            await self._publish_approval_event(
                str(thread_id),
                locked_approval,
                event_type=event_type,
            )
            resume_request_id = str(uuid4())
            resume_payload = build_execution_payload(
                run_id=run_id,
                thread_id=str(thread_id),
                message="",
                user_id=user_id,
                request_id=resume_request_id,
                resume={interrupt_id: resume_decision},
            )
            await self.run_manager.resume_waiting_run(
                run_id,
                lambda: self._execute(
                    run_id=run_id,
                    thread_id=str(thread_id),
                    message="",
                    user_id=user_id,
                    request_id=resume_request_id,
                    resume={
                        interrupt_id: resume_decision,
                    },
                ),
                execution_payload=resume_payload,
            )
            return approval_response(locked_approval)

        locked_approval, _ = await _lock_and_resolve(db, transactional=True)
        if commit:
            await db.commit()
        return approval_response(locked_approval)

    async def cancel_run(
        self,
        thread_id: str,
        run_id: UUID,
        *,
        db: AsyncSession | None = None,
        commit: bool = True,
    ):
        run = await self.run_manager.get_run(run_id)
        if run is None or str(run.thread_id) != thread_id:
            raise ValueError("Run not found")

        if db is not None:
            result = await db.execute(
                select(Run)
                .where(Run.id == run_id, Run.thread_id == UUID(thread_id))
                .with_for_update()
            )
            locked_run = result.scalar_one_or_none()
            if locked_run is None:
                raise ValueError("Run not found")

            now = datetime.now(timezone.utc)
            if locked_run.status in {
                RunStatus.PENDING.value,
                RunStatus.WAITING_APPROVAL.value,
            }:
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
                locked_run.status = RunStatus.CANCELLED.value
                locked_run.finished_at = now
                locked_run.cancel_requested_at = now
                locked_run.execution_owner = None
                locked_run.execution_lease_expires_at = None
                locked_run.execution_heartbeat_at = None
                locked_run.execution_payload = None
                await db.flush()

                for approval in approvals:
                    await self._enqueue_approval_event(
                        db,
                        approval,
                        event_type="approval_cancelled",
                    )
                await enqueue_protocol_event(
                    db,
                    thread_id=thread_id,
                    run_id=str(run_id),
                    event=normalize_activity_end_event(
                        "interrupted",
                        str(run_id),
                    ),
                    dedupe_key=f"run.cancel:{run_id}:activity_end",
                )
                await enqueue_protocol_event(
                    db,
                    thread_id=thread_id,
                    run_id=str(run_id),
                    event=normalize_run_lifecycle_event("interrupted"),
                    dedupe_key=f"run.cancel:{run_id}:lifecycle",
                )
                if commit:
                    await db.commit()
                return

            if locked_run.status == RunStatus.RUNNING.value:
                if locked_run.cancel_requested_at is None:
                    locked_run.cancel_requested_at = now
                await db.flush()
                await enqueue_outbox_event(
                    db,
                    dedupe_key=f"run.cancel:{run_id}",
                    event_type=RUN_CANCEL_EVENT,
                    aggregate_type="run",
                    aggregate_id=run_id,
                    payload={
                        "run_id": str(run_id),
                        "thread_id": thread_id,
                    },
                )
                if commit:
                    await db.commit()
                return

            raise ValueError("Only running runs can be cancelled")

        if run.status in {
            RunStatus.PENDING.value,
            RunStatus.WAITING_APPROVAL.value,
        }:
            async with AsyncSessionLocal() as legacy_db:
                result = await legacy_db.execute(
                    select(ToolApproval).where(
                        ToolApproval.run_id == run_id,
                        ToolApproval.status == "pending",
                    )
                )
                approvals = list(result.scalars().all())
                for approval in approvals:
                    approval.status = "cancelled"
                    approval.resolved_at = datetime.now(timezone.utc)
                await legacy_db.commit()

            await self.run_manager.cancel_run(run_id)
            for approval in approvals:
                await self._publish_approval_event(
                    thread_id,
                    approval,
                    event_type="approval_cancelled",
                )
            await self.event_broker.publish(
                thread_id,
                normalize_activity_end_event("interrupted", str(run_id)),
                str(run_id),
            )
            await self.event_broker.publish(
                thread_id,
                normalize_run_lifecycle_event("interrupted"),
                str(run_id),
            )
            return

        await self.run_manager.cancel_run(run_id)
