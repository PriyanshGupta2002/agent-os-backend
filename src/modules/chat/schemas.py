from pydantic import BaseModel, ConfigDict
from uuid import UUID
from datetime import datetime


class ChatRequest(BaseModel):

    conversation_id: UUID
    message: str


class ChatResponse(BaseModel):
    response: str


from typing import Literal
from pydantic import BaseModel


class AgentActivityEvent(BaseModel):
    type: Literal["activity"] = "activity"

    activity_id: str
    agent: str | None = None

    status: Literal[
        "started",
        "completed",
        "failed",
    ]

    message: str


class AgentTokenEvent(BaseModel):
    type: Literal["token"] = "token"

    content: str


class AgentErrorEvent(BaseModel):
    type: Literal["error"] = "error"

    message: str


class AgentDoneEvent(BaseModel):
    type: Literal["done"] = "done"


class MessageResponse(BaseModel):
    id: UUID
    conversation_id: UUID
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class MessageHistoryResponse(BaseModel):
    messages: list[MessageResponse]
    total: int
