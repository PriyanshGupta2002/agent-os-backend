from typing import Any, Literal, Annotated

from pydantic import BaseModel, ConfigDict, Field

from datetime import datetime, timezone


class RunStartParams(BaseModel):
    assistant_id: str = Field(alias="assistantId")
    input: dict[str, Any]
    config: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None

    model_config = ConfigDict(populate_by_name=True)


class CommandRequest(BaseModel):
    id: int
    method: Literal["run.start"]
    params: RunStartParams


class RunStartResult(BaseModel):
    run_id: str = Field(alias="runId")

    model_config = ConfigDict(populate_by_name=True)


class CommandSuccessResponse(BaseModel):
    type: Literal["success"] = "success"
    id: int
    result: RunStartResult


Channel = Literal[
    "values",
    "updates",
    "messages",
    "tools",
    "lifecycle",
    "input",
    "checkpoints",
    "tasks",
    "custom",
]


class StreamRequest(BaseModel):
    channels: list[Channel] = Field(min_length=1)
    namespaces: list[list[str]] | None = None
    depth: Annotated[int, Field(ge=0)] | None = None
    since: Annotated[int, Field(ge=0)] | None = None


class EventParams(BaseModel):
    namespace: list[str] = Field(default_factory=list)
    timestamp: int
    data: dict[str, Any]


class ProtocolEvent(BaseModel):
    type: Literal["event"] = "event"
    event_id: str | None = Field(default=None, alias="eventId")
    seq: int | None = Field(default=None, ge=0)
    method: str
    params: EventParams

    model_config = ConfigDict(populate_by_name=True)


class CancelRunResponse(BaseModel):
    status: Literal["success"] = "success"
    message: str = "Cancellation requested"
