from typing import Any, Literal, Annotated
from uuid import UUID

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


ApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "answered",
    "expired",
    "failed",
    "cancelled",
]

ApprovalDecision = Literal["approve", "reject", "respond"]


class ToolApprovalResponse(BaseModel):
    approval_id: UUID
    run_id: UUID
    conversation_id: UUID
    provider: str
    integration_name: str | None
    tool_name: str
    summary: str
    arguments: dict[str, Any]
    allowed_decisions: list[ApprovalDecision]
    status: ApprovalStatus
    created_at: datetime
    expires_at: datetime


class PendingApprovalsResponse(BaseModel):
    approvals: list[ToolApprovalResponse]


class ApprovalDecisionRequest(BaseModel):
    decision: ApprovalDecision
    message: str | None = None


class ApprovalResolutionResponse(BaseModel):
    approval_id: UUID
    status: ApprovalStatus
    message: str
