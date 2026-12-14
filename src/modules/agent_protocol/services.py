import asyncio
from typing import Any
from uuid import UUID, uuid4
import logging
from redis.asyncio import Redis

from modules.runs.manager import RunManager
from modules.agent_protocol.redis_broker import RedisEventBroker
from modules.agent_protocol.event_normalizer import (
    create_message_id,
    normalize_activity_event,
    normalize_activity_end_event,
    normalize_agent_activity_event,
    normalize_token_event,
    normalize_message_start,
    normalize_content_block_start,
    normalize_content_block_finish,
    normalize_message_finish,
    normalize_run_lifecycle_event,
)
from modules.chat.services import stream_chat

from db.session import AsyncSessionLocal
from modules.chat.services import save_message


from agents.supervisor import create_agent
from modules.integrations.service import build_user_integration_tools
from db.session import AsyncSessionLocal
from modules.integrations.diagnostics import (
    log_integration_operation,
    reset_integration_request_context,
    set_integration_request_context,
)

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 20_000
RUN_TIMEOUT_SECONDS = 300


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

        thread_uuid = UUID(thread_id)

        run = await self.run_manager.create_run(thread_uuid)

        await self.run_manager.execute_run(
            run.id,
            lambda: self._execute(
                run.id,
                thread_id,
                message,
                user_id,
                request_id or str(uuid4()),
            ),
        )

        return run.id

    async def _execute(
        self,
        run_id: UUID,
        thread_id: str,
        message: str,
        user_id: UUID,
        request_id: str | None = None,
    ):
        diagnostic_context = set_integration_request_context(
            request_id or str(run_id),
            thread_id,
        )

        try:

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

                await save_message(
                    db=db,
                    conversation_id=UUID(thread_id),
                    role="user",
                    content=message,
                )
            message_id = create_message_id()
            content_chunks = []

            agent = create_agent(
                checkpointer=self.checkpointer,
                tools=tools,
            )
            log_integration_operation(
                logger,
                operation="agent.create",
                provider="all",
                mcp_discovery=False,
                tool_execution=False,
                outcome="succeeded",
            )

            # Start assistant message
            await self.event_broker.publish(
                thread_id,
                normalize_message_start(message_id),
                str(run_id),
            )

            # Start text content block
            await self.event_broker.publish(
                thread_id,
                normalize_content_block_start(),
                str(run_id),
            )

            async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
                async for event in stream_chat(
                    agent=agent,
                    message=message,
                    thread_id=thread_id,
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

            # Finish content block
            full_content = "".join(content_chunks)
            async with AsyncSessionLocal() as db:
                await save_message(
                    db=db,
                    conversation_id=UUID(thread_id),
                    role="assistant",
                    content=full_content,
                )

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

            # Finish assistant message
            await self.event_broker.publish(
                thread_id,
                normalize_message_finish(),
                str(run_id),
            )

            # Mark run as completed
            await self.event_broker.publish(
                thread_id,
                normalize_run_lifecycle_event("completed"),
                str(run_id),
            )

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
            # Exception text can carry URLs or provider details: keep it server-side.
            logger.error(
                "agent.run.failed run_id=%s error_type=%s", run_id, type(exc).__name__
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

    async def cancel_run(self, thread_id: str, run_id: UUID):
        run = await self.run_manager.get_run(run_id)

        if run is None or str(run.thread_id) != thread_id:
            raise ValueError("Run not found")

        await self.run_manager.cancel_run(run_id)
