from collections.abc import AsyncIterator

from modules.chat.schemas import (
    AgentActivityEvent,
    AgentDoneEvent,
    AgentTokenEvent,
)


from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modules.chat.models import Message


async def process_chat(agent, message: str, thread_id: str):
    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": message,
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
    )

    return result["messages"][-1].content


async def stream_chat(
    agent,
    message: str,
    thread_id: str,
) -> AsyncIterator[dict]:

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    active_subagents = set()

    async for event in agent.astream_events(
        {"messages": [{"role": "user", "content": message}]},
        config=config,
        version="v2",
    ):
        event_type = event.get("event")
        name = event.get("name")
        run_id = event.get("run_id")

        # Subagent started
        if event_type == "on_chain_start" and name in {
            "researcher",
            "email-writer",
        }:
            active_subagents.add(run_id)

            yield AgentActivityEvent(
                activity_id=run_id,
                agent=name,
                status="started",
                message=f"{name.replace('-', ' ').title()} is working",
            ).model_dump()

        # Subagent completed
        elif event_type == "on_chain_end" and name in {
            "researcher",
            "email-writer",
        }:
            active_subagents.discard(run_id)

            yield AgentActivityEvent(
                activity_id=run_id,
                agent=name,
                status="completed",
                message=f"{name.replace('-', ' ').title()} completed its task",
            ).model_dump()

        # Stream only user-visible text, not subagent reasoning
        elif event_type == "on_chat_model_stream":
            if active_subagents:
                continue

            chunk = event.get("data", {}).get("chunk")
            content = getattr(chunk, "content", "")

            if isinstance(content, str) and content:
                yield AgentTokenEvent(
                    content=content,
                ).model_dump()

            elif isinstance(content, list):
                text_content = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )

                if text_content:
                    yield AgentTokenEvent(
                        content=text_content,
                    ).model_dump()

    yield AgentDoneEvent().model_dump()


async def save_message(
    db: AsyncSession,
    conversation_id: UUID,
    role: str,
    content: str,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
    )

    db.add(message)
    await db.commit()
    await db.refresh(message)

    return message


async def get_conversation_messages(
    db: AsyncSession,
    conversation_id: UUID,
) -> list[Message]:
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )

    return list(result.scalars().all())
