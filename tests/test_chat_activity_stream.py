from types import SimpleNamespace

import pytest

from modules.chat.services import stream_chat


class FakeAgent:
    def __init__(self, events):
        self.events = events

    async def astream_events(self, *args, **kwargs):
        for event in self.events:
            yield event


@pytest.mark.asyncio
async def test_stream_chat_emits_tool_lifecycle_and_response_events():
    events = [
        {
            "event": "on_tool_start",
            "name": "search_repositories",
            "run_id": "tool-1",
            "metadata": {"provider": "github"},
            "data": {"input": {"query": "private input"}},
        },
        {
            "event": "on_tool_start",
            "name": "search_repositories",
            "run_id": "tool-1",
            "metadata": {"provider": "github"},
            "data": {"input": {"query": "duplicate start"}},
        },
        {
            "event": "on_tool_start",
            "name": "get_file_contents",
            "run_id": "tool-2",
            "metadata": {"provider": "github"},
            "data": {"input": {"access_token": "private token"}},
        },
        {
            "event": "on_tool_end",
            "name": "get_file_contents",
            "run_id": "tool-2",
            "data": {"output": "private output"},
        },
        {
            "event": "on_tool_error",
            "name": "search_repositories",
            "run_id": "tool-1",
            "data": {"error": "private tool error"},
        },
        {
            "event": "on_tool_end",
            "name": "search_repositories",
            "run_id": "tool-1",
            "data": {"output": "duplicate event must be ignored"},
        },
        {
            "event": "on_chat_model_stream",
            "name": "agentos-supervisor",
            "run_id": "model-1",
            "data": {"chunk": SimpleNamespace(content="Answer")},
        },
    ]

    result = [
        event
        async for event in stream_chat(
            agent=FakeAgent(events),
            message="Find the repository",
            thread_id="thread-1",
        )
    ]

    activities = [event for event in result if event["type"] == "agent_activity"]
    assert [event["activity_type"] for event in activities] == [
        "thinking",
        "tool_start",
        "tool_start",
        "tool_end",
        "tool_error",
        "response_start",
    ]
    assert [event["tool_call_id"] for event in activities[1:5]] == [
        "tool-1",
        "tool-2",
        "tool-2",
        "tool-1",
    ]
    assert activities[1]["provider"] == "github"
    assert activities[3]["status"] == "completed"
    assert activities[4]["status"] == "failed"
    assert all("private" not in repr(event) for event in activities)

    token_events = [event for event in result if event["type"] == "token"]
    assert [event["content"] for event in token_events] == ["Answer"]
    assert result[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_stream_chat_suppresses_subagent_reasoning_but_keeps_tools():
    events = [
        {
            "event": "on_chain_start",
            "name": "researcher",
            "run_id": "subagent-1",
            "data": {},
        },
        {
            "event": "on_chat_model_stream",
            "name": "researcher-model",
            "run_id": "model-1",
            "data": {"chunk": SimpleNamespace(content="private reasoning")},
        },
        {
            "event": "on_tool_start",
            "name": "search_custom_index",
            "run_id": "tool-1",
            "metadata": {"provider": "internal"},
            "data": {"input": {"query": "private"}},
        },
        {
            "event": "on_tool_end",
            "name": "search_custom_index",
            "run_id": "tool-1",
            "data": {"output": "private"},
        },
        {
            "event": "on_chain_end",
            "name": "researcher",
            "run_id": "subagent-1",
            "data": {},
        },
        {
            "event": "on_chat_model_stream",
            "name": "agentos-supervisor",
            "run_id": "model-2",
            "data": {"chunk": SimpleNamespace(content="final answer")},
        },
    ]

    result = [
        event
        async for event in stream_chat(
            agent=FakeAgent(events),
            message="Search",
            thread_id="thread-1",
        )
    ]

    assert not any(
        event.get("content") == "private reasoning"
        for event in result
    )
    assert any(
        event.get("activity_type") == "tool_start"
        and event.get("tool_name") == "search_custom_index"
        for event in result
    )
    assert "".join(
        event["content"] for event in result if event["type"] == "token"
    ) == "final answer"
