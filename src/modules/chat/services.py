from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from modules.chat.schemas import (
    AgentActivityEvent,
    AgentDoneEvent,
    AgentTokenEvent,
    UsageEvent,
)

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modules.chat.models import Message
from modules.privacy.conversation import (
    extract_trusted_names_from_messages,
    get_conversation_trusted_names,
)
from modules.privacy.service import privacy_service
from modules.privacy.streaming import StreamingPIIRedactor
from langgraph.types import Command


def _usage_metadata_from_output(output: Any) -> dict[str, Any]:
    """Read LangChain usage_metadata from a chat model output message."""
    if output is None:
        return {}
    if isinstance(output, dict):
        usage_metadata = output.get("usage_metadata")
    else:
        usage_metadata = getattr(output, "usage_metadata", None)
    if isinstance(usage_metadata, dict):
        return dict(usage_metadata)
    return {}


def extract_usage_payload(
    run_id: str,
    event_data: dict | None,
    metadata: dict | None,
) -> dict[str, Any] | None:
    """Extract usage payload from an on_chat_model_end event.

    LangChain v2 event data for chat models looks like:
    {"output": AIMessage/AIMessageChunk, "input": ...}.
    Provider and model are in tracer metadata (ls_provider, ls_model_name).
    """
    if not isinstance(event_data, dict):
        return None

    output = event_data.get("output")
    if output is None:
        return None

    usage_metadata = _usage_metadata_from_output(output)
    response_metadata: dict[str, Any] = {}
    if isinstance(output, dict):
        raw_response_metadata = output.get("response_metadata")
        if isinstance(raw_response_metadata, dict):
            response_metadata = raw_response_metadata
    else:
        raw_response_metadata = getattr(output, "response_metadata", None)
        if isinstance(raw_response_metadata, dict):
            response_metadata = raw_response_metadata

    metadata = metadata if isinstance(metadata, dict) else {}
    provider = (
        metadata.get("ls_provider")
        or metadata.get("provider")
        or response_metadata.get("model_provider")
        or "openrouter"
    )
    model_name = (
        metadata.get("ls_model_name")
        or metadata.get("model_name")
        or metadata.get("model")
        or response_metadata.get("model_name")
        or response_metadata.get("model")
        or getattr(output, "name", None)
        or "unknown"
    )

    return {
        "invocation_id": str(uuid4()),
        "run_id": run_id,
        "provider": str(provider),
        "model": str(model_name),
        "usage_source": "api_response",
        "usage_metadata": usage_metadata,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }


async def process_chat(agent, message: str, thread_id: str):
    privacy_service.inspect_user_input(message)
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

    content = result["messages"][-1].content
    if isinstance(content, str):
        trusted_names = extract_trusted_names_from_messages(
            result.get("messages", [])
        )
        return privacy_service.protect_assistant_response(
            content,
            trusted_names=trusted_names,
        ).text
    return content


async def stream_chat(
    agent,
    message: str,
    thread_id: str,
    resume: dict[str, Any] | None = None,
    callbacks: list[Any] | None = None,
) -> AsyncIterator[dict]:

    config: dict[str, Any] = {
        "configurable": {
            "thread_id": thread_id,
        }
    }
    if callbacks:
        config["callbacks"] = list(callbacks)

    active_subagents = set()
    started_tool_calls: dict[str, dict[str, str | None]] = {}
    completed_tool_calls: set[str] = set()
    response_started = False
    pii_stream: StreamingPIIRedactor | None = None

    try:
        trusted_names = await get_conversation_trusted_names(
            agent,
            thread_id,
            message,
        )
        pii_stream = StreamingPIIRedactor(trusted_names=trusted_names)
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
                        "tool_end"
                        if event_type == "on_tool_end"
                        else "tool_error"
                    ),
                    "tool_call_id": tool_call_id,
                    "tool_name": tool["tool_name"],
                    "provider": tool["provider"],
                    "status": (
                        "completed" if event_type == "on_tool_end" else "failed"
                    ),
                }
                continue

            # Completed LLM invocation: extract usage metadata for cost tracking.
            # Each on_chat_model_end is one real model call (supervisor or
            # subagent); streaming chunks are NOT counted here.
            if event_type == "on_chat_model_end" and run_id:
                usage_payload = extract_usage_payload(
                    run_id=str(run_id),
                    event_data=event_data,
                    metadata=metadata,
                )
                if usage_payload is not None:
                    yield {"type": "usage", **usage_payload}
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

            # Stream only user-visible text, not subagent reasoning.
            elif event_type == "on_chat_model_stream":
                if active_subagents:
                    continue

                chunk = (
                    event_data.get("chunk")
                    if isinstance(event_data, dict)
                    else None
                )
                content = getattr(chunk, "content", "")
                if isinstance(content, str):
                    text_content = content
                elif isinstance(content, list):
                    text_content = "".join(
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                    )
                else:
                    text_content = ""
                if not text_content:
                    continue

                safe_content = pii_stream.feed(text_content)
                if safe_content:
                    if not response_started:
                        response_started = True
                        yield {
                            "type": "agent_activity",
                            "activity_type": "response_start",
                            "status": "running",
                        }
                    yield AgentTokenEvent(content=safe_content).model_dump()

        tail = pii_stream.flush()
        if tail:
            if not response_started:
                response_started = True
                yield {
                    "type": "agent_activity",
                    "activity_type": "response_start",
                    "status": "running",
                }
            yield AgentTokenEvent(content=tail).model_dump()

        yield AgentDoneEvent().model_dump()
    finally:
        if pii_stream is not None:
            pii_stream.close()


async def save_message(
    db: AsyncSession,
    conversation_id: UUID,
    role: str,
    content: str,
    run_id: UUID | None = None,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        run_id=run_id,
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