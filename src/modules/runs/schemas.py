from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class RecentRunResponse(BaseModel):
    id: UUID
    conversation_id: UUID
    conversation_title: str
    status: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error: str | None


class RecentActivityResponse(BaseModel):
    id: str
    run_id: UUID
    conversation_id: UUID
    conversation_title: str
    agent: str
    status: Literal["started", "completed", "failed"]
    occurred_at: datetime


class RunActivityListResponse(BaseModel):
    runs: list[RecentRunResponse]
    activities: list[RecentActivityResponse]
