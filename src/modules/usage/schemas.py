"""Schemas for feedback and usage analytics APIs."""

from datetime import date, datetime
from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class FeedbackCreate(BaseModel):
    action: Literal["like", "dislike"]
    comment: str | None = Field(default=None, max_length=2000)


class FeedbackResponse(BaseModel):
    id: UUID
    user_id: UUID
    conversation_id: UUID
    message_id: UUID
    action: Literal["like", "dislike"]
    comment: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class UsageSummaryEvent(BaseModel):
    """Aggregate totals from the user's LLM usage events."""
    total_estimated_usd: float | None = None
    total_estimated_inr: float | None = None
    total_input_tokens: Optional[int] = 0
    total_output_tokens: Optional[int] = 0
    total_cached_input_tokens: Optional[int] = 0
    total_reasoning_tokens: Optional[int] = 0
    total_invocations: int = 0
    unpriced_invocations: int = 0
    missing_usage_invocations: int = 0


class PerResponseAverage(BaseModel):
    """Average cost per priced assistant response."""
    average_cost_usd: float | None = None
    average_cost_inr: float | None = None
    priced_responses: int = 0
    unpriced_responses: int = 0


class DailyTimelineItem(BaseModel):
    date: date
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_usd: float | None = None
    estimated_inr: float | None = None
    priced_invocations: int = 0
    unpriced_invocations: int = 0


class ModelBreakdownItem(BaseModel):
    provider: str
    model: str
    invocation_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_usd: float | None = None
    estimated_inr: float | None = None
    unpriced_invocations: int = 0


class UsageSummary(BaseModel):
    summary: UsageSummaryEvent
    per_response_average: PerResponseAverage
    daily_timeline: list[DailyTimelineItem]
    model_breakdown: list[ModelBreakdownItem]
    total_assistant_responses: int = 0


class InvocationDetail(BaseModel):
    """One LLM invocation within a message."""
    invocation_id: str
    provider: str
    model: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    estimated_usd: float | None = None
    estimated_inr: float | None = None
    pricing_status: Literal["priced", "unpriced"] = "unpriced"
    usage_available: bool = False
    recorded_at: datetime


class MessageUsageResponse(BaseModel):
    message_id: UUID
    conversation_id: UUID
    run_id: Optional[UUID] = None
    aggregate_input_tokens: int = 0
    aggregate_output_tokens: int = 0
    aggregate_estimated_usd: float | None = None
    aggregate_estimated_inr: float | None = None
    pricing_status: Literal["priced", "unpriced", "partial"] = "unpriced"
    usage_available: bool = False
    invocations: list[InvocationDetail] = []
    models: list[ModelBreakdownItem] = []


class UsageHistoryItem(BaseModel):
    """One assistant response in usage history (aggregate over its invocations)."""
    message_id: Optional[UUID] = None
    run_id: Optional[UUID] = None
    conversation_id: UUID
    recorded_at: datetime
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_usd: float | None = None
    estimated_inr: float | None = None
    pricing_status: Literal["priced", "unpriced", "partial"] = "unpriced"
    models: list[str] = []


class UsageHistoryResponse(BaseModel):
    items: list[UsageHistoryItem]
    next_cursor: Optional[str] = None
