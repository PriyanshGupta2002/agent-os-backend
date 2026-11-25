import asyncio
from typing import Any
from uuid import UUID

from modules.runs.manager import RunManager
from modules.agent_protocol.redis_broker import RedisEventBroker
from modules.agent_protocol.event_normalizer import (
    create_message_id,
    normalize_activity_event,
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


class AgentProtocolService:
    def __init__(
        self,
        agent: Any,
        run_manager: RunManager,
        event_broker: RedisEventBroker,
    ):
        self.agent = agent
        self.run_manager = run_manager
        self.event_broker = event_broker

    async def start_run(
        self,
        thread_id: str,
        input_data: dict[str, Any],
    ) -> UUID:
        messages = input_data.get("messages", [])

        if not messages:
            raise ValueError("Input must contain at least one message")

        message = messages[-1]["content"]

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message content must be a non-empty string")

        thread_uuid = UUID(thread_id)

        run = await self.run_manager.create_run(thread_uuid)

        await self.run_manager.execute_run(
            run.id,
            lambda: self._execute(
                run.id,
                thread_id,
                message,
            ),
        )

        return run.id

    async def _execute(
        self,
        run_id: UUID,
        thread_id: str,
        message: str,
    ):

        try:

            async with AsyncSessionLocal() as db:
                await save_message(
                    db=db,
                    conversation_id=UUID(thread_id),
                    role="user",
                    content=message,
                )
            message_id = create_message_id()
            content_chunks = []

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

            async for event in stream_chat(
                self.agent,
                message=message,
                thread_id=thread_id,
            ):
                if event["type"] == "activity":
                    protocol_event = normalize_activity_event(event)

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
                normalize_run_lifecycle_event("interrupted"),
                str(run_id),
            )
            raise

        except Exception as exc:
            await self.event_broker.publish(
                thread_id,
                normalize_run_lifecycle_event(
                    "failed",
                    error=str(exc),
                ),
                str(run_id),
            )
            raise

    async def cancel_run(self, thread_id: str, run_id: UUID):
        run = await self.run_manager.get_run(run_id)

        if run is None or str(run.thread_id) != thread_id:
            raise ValueError("Run not found")

        await self.run_manager.cancel_run(run_id)
