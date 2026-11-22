from modules.agent_protocol.event_normalizer import (
    normalize_activity_event,
    normalize_token_event,
)


def test_normalize_activity_event():

    event = {
        "type": "activity",
        "activity_id": "abc123",
        "agent": "researcher",
        "status": "started",
        "message": "Researcher is working",
    }

    result = normalize_activity_event(event)

    assert result.method == "lifecycle"
    assert result.params.namespace == ["researcher"]
    assert result.params.data["event"] == "started"
    assert result.params.data["graphName"] == "researcher"
    assert result.params.timestamp > 0


def test_normalize_token_event():
    event = {
        "type": "token",
        "content": "Hello",
    }

    result = normalize_token_event(event)

    assert result.method == "messages"
    assert result.params.data["event"] == "content-block-delta"
    assert result.params.data["index"] == 0
    assert result.params.data["delta"]["text"] == "Hello"


def test_normalize_assistant_message():
    from modules.agent_protocol.event_normalizer import (
        normalize_assistant_message,
    )

    events = normalize_assistant_message("Hello AgentOS")

    assert len(events) == 5

    assert events[0].params.data["event"] == "message-start"
    assert events[1].params.data["event"] == "content-block-start"
    assert events[2].params.data["event"] == "content-block-delta"
    assert events[3].params.data["event"] == "content-block-finish"
    assert events[4].params.data["event"] == "message-finish"

    assert events[0].params.data["id"]
    assert events[2].params.data["delta"]["text"] == "Hello AgentOS"
