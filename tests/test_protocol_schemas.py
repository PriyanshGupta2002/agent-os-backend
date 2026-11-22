from modules.agent_protocol.schemas import CommandRequest

# payload = {
#     "id": 1,
#     "method": "run.start",
#     "params": {
#         "assistantId": "agent",
#         "input": {"messages": [{"role": "user", "content": "Hello AgentOS"}]},
#     },
# }

# command = CommandRequest.model_validate(payload)

# print(command.params.assistant_id)
# print(command.params.input)


from modules.agent_protocol.schemas import StreamRequest

payload = {
    "channels": ["messages", "lifecycle", "tools"],
    "since": 0,
    "depth": 2,
}

stream_request = StreamRequest.model_validate(payload)

print(stream_request.channels)
print(stream_request.since)
print(stream_request.depth)


from modules.agent_protocol.schemas import ProtocolEvent
from datetime import datetime, timezone

event = ProtocolEvent(
    event_id="evt_001",
    seq=1,
    method="lifecycle",
    params={
        "namespace": [],
        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
        "data": {
            "event": "started",
        },
    },
)

print(event.model_dump())
print(event.model_dump_json(by_alias=True, exclude_none=True))
