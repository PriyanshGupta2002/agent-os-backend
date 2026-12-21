import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from redis.asyncio import Redis
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from agents.guardrails import SECRET_PATTERN, ToolPolicy, tool_policy
from agents.supervisor import create_agent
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
from modules.agent_protocol.schemas import ToolApprovalResponse
from modules.chat.services import save_message, stream_chat
from modules.integrations.diagnostics import (
    log_integration_operation,
    reset_integration_request_context,
    set_integration_request_context,
)
from modules.integrations.service import build_user_integration_tools
from modules.runs.manager import RunManager, RunPaused, RunStatus
from modules.runs.models import Run, ToolApproval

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
        return text[:1000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return "[unsupported value]"


def summarize_tool(provider: str, tool_name: str) -> str:
    return TOOL_SUMMARIES.get(
        (provider.casefold(), tool_name.casefold()),
        f"Run {tool_name} using {provider}",
    )


def approval_response(approval: ToolApproval) -> ToolApprovalResponse:
    return ToolApprovalResponse(
        approval_id=approval.id,
        run_id=approval.run_id,
        conversation_id=approval.conversation_id,
        provider=approval.provider,
        integration_name=approval.integration_name,
        tool_name=approval.tool_name,
        summary=approval.summary,
        arguments=sanitize_approval_arguments(approval.arguments),
        allowed_decisions=list(
            allowed_decisions(approval.provider, approval.tool_name)
        ),
        status=approval.status,
        created_at=approval.created_at,
        expires_at=approval.expires_at,
    )


class AgentProtocolService:
    def __init__(
        self,
        agent: Any,
        run_manager: RunManager,
        event_broker: RedisEventBroker,
        checkpointer: Any = None,
        redis: Redis | None = None,
    ):
        self.agent = agent
        self.run_manager = run_manager
        self.event_broker = event_broker
        self.checkpointer = checkpointer
        self.redis = redis

    async def start_run(
        self,
        thread_id: str,
        input_data: dict[str, Any],
        user_id: UUID,
        request_id: str | None = None,
    ) -> UUID:
        messages = input_data.get("messages", [])
        if not messages:
            raise ValueError("Input must contain at least one message")

        message = messages[-1]["content"]
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message content must be a non-empty string")
        if len(message) > MAX_INPUT_CHARS:
            raise ValueError(f"Message exceeds {MAX_INPUT_CHARS} characters")

        run = await self.run_manager.create_run(UUID(thread_id))
        await self.run_manager.execute_run(
            run.id,
            lambda: self._execute(
                run_id=run.id,
                thread_id=thread_id,
                message=message,
                user_id=user_id,
                request_id=request_id or str(uuid4()),
            ),
        )
        return run.id

    async def _build_agent(self, user_id: UUID):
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
        agent = create_agent(checkpointer=self.checkpointer, tools=tools)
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
            await db.commit()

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
        status = {
            "approval_required": "pending",
            "approval_resolved": "approved",
            "approval_answered": "answered",
            "approval_rejected": "rejected",
            "approval_expired": "expired",
            "approval_cancelled": "cancelled",
        }[event_type]
        event = normalize_tool_approval_event(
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
        try:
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
            agent, tools = await self._build_agent(user_id)
            if resume is None:
                async with AsyncSessionLocal() as db:
                    await save_message(
                        db=db,
                        conversation_id=UUID(thread_id),
                        role="user",
                        content=message,
                    )
                await self.event_broker.publish(
                    thread_id,
                    normalize_message_start(create_message_id()),
                    str(run_id),
                )
                await self.event_broker.publish(
                    thread_id,
                    normalize_content_block_start(),
                    str(run_id),
                )

            content_chunks: list[str] = []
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
                        content_chunks.append(event["content"])
                        protocol_event = normalize_token_event(event)
                    elif event["type"] == "done":
                        continue
                    else:
                        continue

                    await self.event_broker.publish(
                        thread_id,
                        protocol_event,
                        str(run_id),
                    )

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
                    await self.event_broker.publish(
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
            async with AsyncSessionLocal() as db:
                await save_message(
                    db=db,
                    conversation_id=UUID(thread_id),
                    role="assistant",
                    content=full_content,
                )
                run = await db.get(Run, run_id)
                if run is not None:
                    run.partial_response = None
                    await db.commit()

            await self.event_broker.publish(
                thread_id,
                normalize_activity_end_event("completed", str(run_id)),
                str(run_id),
            )
            await self.event_broker.publish(
                thread_id,
                normalize_content_block_finish(full_content),
                str(run_id),
            )
            await self.event_broker.publish(
                thread_id,
                normalize_message_finish(),
                str(run_id),
            )
            await self.event_broker.publish(
                thread_id,
                normalize_run_lifecycle_event("completed"),
                str(run_id),
            )

        except RunPaused:
            raise
        except asyncio.CancelledError:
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
            raise
        except Exception as exc:
            logger.error(
                "agent.run.failed run_id=%s error_type=%s",
                run_id,
                type(exc).__name__,
            )
            await self.event_broker.publish(
                thread_id,
                normalize_activity_end_event("failed", str(run_id)),
                str(run_id),
            )
            await self.event_broker.publish(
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
            async with AsyncSessionLocal() as db:
                for approval in expired:
                    current = await db.get(ToolApproval, approval.id)
                    if current is not None and current.status == "pending":
                        current.status = "expired"
                        current.resolved_at = datetime.now(timezone.utc)
                await db.commit()
            for approval in expired:
                approval.status = "expired"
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

        async with AsyncSessionLocal() as db:
            approval = await db.get(ToolApproval, approval_id)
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
                return approval_response(approval)
            if approval.status != "pending":
                raise ValueError("Approval is no longer pending")

        agent, _ = await self._build_agent(user_id)
        snapshot = await agent.aget_state(
            {"configurable": {"thread_id": str(thread_id)}}
        )
        matching_interrupt = next(
            (
                interrupt
                for task in snapshot.tasks
                for interrupt in task.interrupts
                if interrupt.id == approval.interrupt_id
            ),
            None,
        )
        if (
            matching_interrupt is None
            or not isinstance(matching_interrupt.value, dict)
            or matching_interrupt.value.get("tool_call_id") != approval.tool_call_id
            or matching_interrupt.value.get("name") != approval.tool_alias
            or matching_interrupt.value.get("args") != approval.arguments
        ):
            raise ValueError("Approval is stale or no longer matches the paused tool call")

        now = datetime.now(timezone.utc)
        expired = approval.expires_at <= now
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

        interrupt_id = approval.interrupt_id

        async with AsyncSessionLocal() as db:
            locked_approval_result = await db.execute(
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
            if locked_approval.status != "pending":
                if locked_approval.status == resolved_status:
                    return approval_response(locked_approval)
                raise ValueError("Approval is no longer pending")

            locked_run_result = await db.execute(
                select(Run)
                .where(Run.id == run_id, Run.thread_id == thread_id)
                .with_for_update()
            )
            locked_run = locked_run_result.scalar_one_or_none()
            if locked_run is None:
                raise ValueError("Run not found")
            if locked_run.status != RunStatus.WAITING_APPROVAL.value:
                raise ValueError("Run is not waiting for approval")

            locked_approval.status = resolved_status
            locked_approval.resolved_at = now
            await db.commit()

        await self._publish_approval_event(
            str(thread_id),
            locked_approval,
            event_type=(
                "approval_expired"
                if expired
                else "approval_answered"
                if decision == "respond"
                else "approval_resolved"
                if decision == "approve"
                else "approval_rejected"
            ),
        )
        await self.run_manager.resume_waiting_run(
            run_id,
            lambda: self._execute(
                run_id=run_id,
                thread_id=str(thread_id),
                message="",
                user_id=user_id,
                request_id=str(uuid4()),
                resume={
                    interrupt_id: resume_decision,
                },
            ),
        )
        return approval_response(locked_approval)

    async def cancel_run(self, thread_id: str, run_id: UUID):
        run = await self.run_manager.get_run(run_id)
        if run is None or str(run.thread_id) != thread_id:
            raise ValueError("Run not found")

        if run.status == RunStatus.WAITING_APPROVAL.value:
            async with AsyncSessionLocal() as db:
                result = await db.execute(
                    select(ToolApproval).where(
                        ToolApproval.run_id == run_id,
                        ToolApproval.status == "pending",
                    )
                )
                approvals = list(result.scalars().all())
                for approval in approvals:
                    approval.status = "cancelled"
                    approval.resolved_at = datetime.now(timezone.utc)
                await db.commit()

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
