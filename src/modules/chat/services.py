from collections.abc import AsyncIterator
from typing import Any

from modules.chat.schemas import (
    AgentActivityEvent,
    AgentDoneEvent,
    AgentTokenEvent,
)


from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modules.chat.models import Message
from langgraph.types import Command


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
    resume: dict[str, Any] | None = None,
) -> AsyncIterator[dict]:

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    active_subagents = set()
    started_tool_calls: dict[str, dict[str, str | None]] = {}
    completed_tool_calls: set[str] = set()
    response_started = False

    yield {
        "type": "agent_activity",
        "activity_type": "thinking",
        "status": "running",
    }

    graph_input = (
        {"messages": [{"role": "user", "content": message}]}
        if resume is None
        else Command(resume=resume)
    )

    async for event in agent.astream_events(
        graph_input,
        config=config,
        version="v2",
    ):
        event_type = event.get("event")
        name = event.get("name")
        run_id = event.get("run_id")
        event_data = event.get("data")
        metadata = event.get("metadata")

        if event_type == "on_tool_start" and run_id:
            tool_call_id = str(run_id)
            if tool_call_id in started_tool_calls:
                continue

            provider = (
                metadata.get("provider")
                if isinstance(metadata, dict)
                and isinstance(metadata.get("provider"), str)
                else None
            )
            tool_name = (
                metadata.get("mcp_tool_name")
                if isinstance(metadata, dict)
                and isinstance(metadata.get("mcp_tool_name"), str)
                else name if isinstance(name, str) else "unknown_tool"
            )
            started_tool_calls[tool_call_id] = {
                "tool_name": tool_name,
                "provider": provider,
            }
            yield {
                "type": "agent_activity",
                "activity_type": "tool_start",
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "provider": provider,
                "status": "running",
            }
            continue

        if event_type in {"on_tool_end", "on_tool_error"} and run_id:
            tool_call_id = str(run_id)
            tool = started_tool_calls.get(tool_call_id)
            if tool is None or tool_call_id in completed_tool_calls:
                continue

            completed_tool_calls.add(tool_call_id)
            yield {
                "type": "agent_activity",
                "activity_type": (
                    "tool_end" if event_type == "on_tool_end" else "tool_error"
                ),
                "tool_call_id": tool_call_id,
                "tool_name": tool["tool_name"],
                "provider": tool["provider"],
                "status": (
                    "completed" if event_type == "on_tool_end" else "failed"
                ),
            }
            continue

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

            chunk = event_data.get("chunk") if isinstance(event_data, dict) else None
            content = getattr(chunk, "content", "")

            if isinstance(content, str) and content:
                if not response_started:
                    response_started = True
                    yield {
                        "type": "agent_activity",
                        "activity_type": "response_start",
                        "status": "running",
                    }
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
                    if not response_started:
                        response_started = True
                        yield {
                            "type": "agent_activity",
                            "activity_type": "response_start",
                            "status": "running",
                        }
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
