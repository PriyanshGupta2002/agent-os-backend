"""Usage analytics API endpoints."""

from datetime import date, datetime, timezone, timedelta
from decimal import Decimal
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import (
    select, func, and_, or_, cast, Date, asc, desc,
)
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.chat.models import Message
from modules.usage.models import LlmUsageEvent
from modules.usage.schemas import (
    UsageSummary,
    UsageSummaryEvent,
    PerResponseAverage,
    DailyTimelineItem,
    ModelBreakdownItem,
    MessageUsageResponse,
    InvocationDetail,
    UsageHistoryResponse,
    UsageHistoryItem,
    FeedbackResponse,
)

router = APIRouter(prefix="/usage", tags=["Usage Analytics"])


@router.get("/summary")
async def usage_summary(
    from_date: Optional[date] = Query(None, alias="from"),
    to_date: Optional[date] = Query(None, alias="to"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Aggregate LLM usage and estimated cost for the authenticated user.

    All metrics are scoped to the authenticated user. Missing usage metadata
    is distinguished from zero tokens; unpriced invocations are reported
    explicitly rather than treated as free.
    """
    # Build base query scoped by user + optional date range.
    filters = [LlmUsageEvent.user_id == current_user.id]
    if from_date:
        filters.append(LlmUsageEvent.recorded_at >= datetime.combine(from_date, datetime.min.time(), tzinfo=timezone.utc))
    if to_date:
        filters.append(LlmUsageEvent.recorded_at <= datetime.combine(to_date, datetime.max.time(), tzinfo=timezone.utc))

    # ---- Totals ----
    total_result = await db.execute(
        select(
            func.sum(LlmUsageEvent.input_tokens),
            func.sum(LlmUsageEvent.output_tokens),
            func.sum(LlmUsageEvent.cached_input_tokens),
            func.sum(LlmUsageEvent.reasoning_tokens),
            func.sum(LlmUsageEvent.estimated_usd),
            func.sum(LlmUsageEvent.estimated_inr),
            func.count(LlmUsageEvent.id),
            func.count(LlmUsageEvent.id).filter(
                LlmUsageEvent.pricing_version_id.is_(None)
            ),  # unpriced invocations
            func.count(LlmUsageEvent.id).filter(
                LlmUsageEvent.input_tokens.is_(None)
                & LlmUsageEvent.output_tokens.is_(None)
            ),  # missing usage
        ).where(*filters)
    )
    row = total_result.one()

    total_input_tokens = row[0] or 0
    total_output_tokens = row[1] or 0
    total_cached_input_tokens = row[2] or 0
    total_reasoning_tokens = row[3] or 0
    total_estimated_usd = row[4]
    total_estimated_inr = row[5]
    total_invocations = row[6] or 0
    unpriced_invocations = row[7] or 0
    missing_usage_invocations = row[8] or 0

    # ---- Daily timeline ----
    daily_result = await db.execute(
        select(
            cast(LlmUsageEvent.recorded_at, Date).label("day"),
            func.sum(LlmUsageEvent.input_tokens).label("input_tokens"),
            func.sum(LlmUsageEvent.output_tokens).label("output_tokens"),
            func.sum(LlmUsageEvent.estimated_usd).label("usd"),
            func.sum(LlmUsageEvent.estimated_inr).label("inr"),
            func.count(LlmUsageEvent.id).filter(
                LlmUsageEvent.pricing_version_id.is_not(None)
            ).label("priced_count"),
            func.count(LlmUsageEvent.id).filter(
                LlmUsageEvent.pricing_version_id.is_(None)
            ).label("unpriced_count"),
        )
        .where(*filters)
        .group_by(cast(LlmUsageEvent.recorded_at, Date))
        .order_by(asc("day"))
    )
    daily_timeline = [
        DailyTimelineItem(
            date=r.day,
            input_tokens=int(r.input_tokens or 0),
            output_tokens=int(r.output_tokens or 0),
            estimated_usd=r.usd,
            estimated_inr=r.inr,
            priced_invocations=int(r.priced_count or 0),
            unpriced_invocations=int(r.unpriced_count or 0),
        )
        for r in daily_result.all()
    ]

    # ---- Model breakdown ----
    model_result = await db.execute(
        select(
            LlmUsageEvent.provider,
            LlmUsageEvent.model,
            func.count(LlmUsageEvent.id).label("invocation_count"),
            func.sum(LlmUsageEvent.input_tokens).label("input_tokens"),
            func.sum(LlmUsageEvent.output_tokens).label("output_tokens"),
            func.sum(LlmUsageEvent.estimated_usd).label("usd"),
            func.sum(LlmUsageEvent.estimated_inr).label("inr"),
            func.count(LlmUsageEvent.id).filter(
                LlmUsageEvent.pricing_version_id.is_(None)
            ).label("unpriced_count"),
        )
        .where(*filters)
        .group_by(LlmUsageEvent.provider, LlmUsageEvent.model)
        .order_by(desc("invocation_count"))
    )
    model_breakdown = [
        ModelBreakdownItem(
            provider=r.provider,
            model=r.model,
            invocation_count=int(r.invocation_count or 0),
            input_tokens=int(r.input_tokens or 0),
            output_tokens=int(r.output_tokens or 0),
            estimated_usd=r.usd,
            estimated_inr=r.inr,
            unpriced_invocations=int(r.unpriced_count or 0),
        )
        for r in model_result.all()
    ]

    # ---- Per-response average ----
    # One response per distinct run (or event, when a run_id is missing).
    # A response is priced if at least one of its invocations has pricing.
    response_key = func.coalesce(LlmUsageEvent.run_id, LlmUsageEvent.id)
    responses_result = await db.execute(
        select(
            response_key.label("response_key"),
            func.sum(LlmUsageEvent.estimated_usd).label("total_usd"),
            func.sum(LlmUsageEvent.estimated_inr).label("total_inr"),
            func.count(LlmUsageEvent.id).filter(
                LlmUsageEvent.pricing_version_id.is_not(None)
            ).label("priced_count"),
        )
        .where(*filters)
        .group_by(response_key)
    )
    response_rows = responses_result.all()
    total_responses = len(response_rows)
    priced_rows = [
        row for row in response_rows if (row.priced_count or 0) > 0
    ]
    priced_responses = len(priced_rows)
    unpriced_responses = total_responses - priced_responses

    usd_values = [
        row.total_usd for row in priced_rows if row.total_usd is not None
    ]
    inr_values = [
        row.total_inr for row in priced_rows if row.total_inr is not None
    ]
    average_cost_usd = (
        sum(usd_values, Decimal("0")) / priced_responses
        if priced_responses and usd_values
        else None
    )
    average_cost_inr = (
        sum(inr_values, Decimal("0")) / priced_responses
        if priced_responses and inr_values
        else None
    )

    summary = UsageSummaryEvent(
        total_estimated_usd=total_estimated_usd,
        total_estimated_inr=total_estimated_inr,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_cached_input_tokens=total_cached_input_tokens,
        total_reasoning_tokens=total_reasoning_tokens,
        total_invocations=total_invocations,
        unpriced_invocations=unpriced_invocations,
        missing_usage_invocations=missing_usage_invocations,
    )

    avg = PerResponseAverage(
        average_cost_usd=average_cost_usd,
        average_cost_inr=average_cost_inr,
        priced_responses=priced_responses,
        unpriced_responses=unpriced_responses,
    )

    return UsageSummary(
        summary=summary,
        per_response_average=avg,
        daily_timeline=daily_timeline,
        model_breakdown=model_breakdown,
        total_assistant_responses=total_responses,
    )


@router.get("/messages/{message_id}", response_model=MessageUsageResponse)
async def message_usage(
    message_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Per-message usage: aggregate and individual invocation details.

    Validates ownership via conversation FK.
    """
    try:
        message_uuid = UUID(message_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )

    msg_result = await db.execute(
        select(Message)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Message.id == message_uuid,
            Conversation.user_id == current_user.id,
        )
    )
    message = msg_result.scalar_one_or_none()
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )

    run_id = message.run_id
    filters = [LlmUsageEvent.conversation_id == message.conversation_id]
    if run_id:
        filters.append(LlmUsageEvent.run_id == run_id)
    else:
        filters.append(LlmUsageEvent.message_id == message.id)

    invocations_result = await db.execute(
        select(LlmUsageEvent)
        .where(*filters)
        .order_by(LlmUsageEvent.recorded_at.asc())
    )
    invocations = invocations_result.scalars().all()

    aggregate_input = 0
    aggregate_output = 0
    aggregate_usd = None
    aggregate_inr = None
    any_priced = False
    any_unpriced = False
    any_available = False

    details = []
    model_map: dict[tuple[str, str], dict] = {}
    for inv in invocations:
        inp = inv.input_tokens or 0
        out = inv.output_tokens or 0
        aggregate_input += inp
        aggregate_output += out
        if inv.input_tokens is not None or inv.output_tokens is not None:
            any_available = True
        if inv.pricing_version_id is not None:
            any_priced = True
        else:
            any_unpriced = True
        if inv.estimated_usd is not None:
            aggregate_usd = (aggregate_usd or Decimal("0")) + inv.estimated_usd
        if inv.estimated_inr is not None:
            aggregate_inr = (aggregate_inr or Decimal("0")) + inv.estimated_inr

        key = (inv.provider, inv.model)
        if key not in model_map:
            model_map[key] = {
                "provider": inv.provider,
                "model": inv.model,
                "invocation_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_usd": Decimal("0"),
                "estimated_inr": Decimal("0"),
                "unpriced_invocations": 0,
            }
        m = model_map[key]
        m["invocation_count"] += 1
        m["input_tokens"] += inp
        m["output_tokens"] += out
        if inv.estimated_usd is not None:
            m["estimated_usd"] += inv.estimated_usd
        if inv.estimated_inr is not None:
            m["estimated_inr"] += inv.estimated_inr
        if inv.pricing_version_id is None:
            m["unpriced_invocations"] += 1

        details.append(
            InvocationDetail(
                invocation_id=inv.invocation_id,
                provider=inv.provider,
                model=inv.model,
                input_tokens=inv.input_tokens,
                output_tokens=inv.output_tokens,
                cached_input_tokens=inv.cached_input_tokens,
                reasoning_tokens=inv.reasoning_tokens,
                estimated_usd=inv.estimated_usd,
                estimated_inr=inv.estimated_inr,
                pricing_status="priced" if inv.pricing_version_id else "unpriced",
                usage_available=inv.input_tokens is not None or inv.output_tokens is not None,
                recorded_at=inv.recorded_at,
            )
        )

    pricing_status = "unpriced"
    if any_priced and any_unpriced:
        pricing_status = "partial"
    elif any_priced:
        pricing_status = "priced"

    models = [
        ModelBreakdownItem(**v) for v in model_map.values()
    ]

    return MessageUsageResponse(
        message_id=message.id,
        conversation_id=message.conversation_id,
        run_id=run_id,
        aggregate_input_tokens=aggregate_input,
        aggregate_output_tokens=aggregate_output,
        aggregate_estimated_usd=aggregate_usd,
        aggregate_estimated_inr=aggregate_inr,
        pricing_status=pricing_status,
        usage_available=any_available,
        invocations=details,
        models=models,
    )


@router.get("/history", response_model=UsageHistoryResponse)
async def usage_history(
    from_date: Optional[date] = Query(None, alias="from"),
    to_date: Optional[date] = Query(None, alias="to"),
    limit: int = Query(50, ge=1, le=100),
    cursor: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Paginated usage history grouped by assistant message/run.

    Stable ordering by recorded_at descending. Cursor is the recorded_at of
    the last item of the previous page.
    """
    filters = [LlmUsageEvent.user_id == current_user.id]
    if from_date:
        filters.append(LlmUsageEvent.recorded_at >= datetime.combine(from_date, datetime.min.time(), tzinfo=timezone.utc))
    if to_date:
        filters.append(LlmUsageEvent.recorded_at <= datetime.combine(to_date, datetime.max.time(), tzinfo=timezone.utc))
    if cursor:
        filters.append(LlmUsageEvent.recorded_at < datetime.fromisoformat(cursor))

    result = await db.execute(
        select(LlmUsageEvent)
        .where(*filters)
        .order_by(desc(LlmUsageEvent.recorded_at))
        .limit(limit + 1)
    )
    rows = result.scalars().all()

    has_more = len(rows) > limit
    rows = rows[:limit]

    # Aggregate by run_id to avoid duplicating multi-invocation responses.
    by_run: dict[str, UsageHistoryItem] = {}
    pricing_flags: dict[str, list[bool]] = {}
    for r in rows:
        run_key = str(r.run_id) if r.run_id else str(r.id)
        if run_key not in by_run:
            by_run[run_key] = UsageHistoryItem(
                message_id=None,
                run_id=r.run_id,
                conversation_id=r.conversation_id,
                recorded_at=r.recorded_at,
                input_tokens=0,
                output_tokens=0,
                estimated_usd=None,
                estimated_inr=None,
                pricing_status="unpriced",
                models=[],
            )
            pricing_flags[run_key] = [False, False]  # [priced, unpriced]
        item = by_run[run_key]
        if r.input_tokens is not None:
            item.input_tokens += r.input_tokens
        if r.output_tokens is not None:
            item.output_tokens += r.output_tokens
        if r.estimated_usd is not None:
            item.estimated_usd = (item.estimated_usd or Decimal("0")) + r.estimated_usd
        if r.estimated_inr is not None:
            item.estimated_inr = (item.estimated_inr or Decimal("0")) + r.estimated_inr
        if r.pricing_version_id is not None:
            pricing_flags[run_key][0] = True
        else:
            pricing_flags[run_key][1] = True
        if r.provider and r.model:
            model_label = f"{r.provider}/{r.model}"
            if model_label not in item.models:
                item.models.append(model_label)
        if item.recorded_at < r.recorded_at:
            item.recorded_at = r.recorded_at

    for run_key, item in by_run.items():
        priced, unpriced = pricing_flags[run_key]
        if priced and unpriced:
            item.pricing_status = "partial"
        elif priced:
            item.pricing_status = "priced"
        else:
            item.pricing_status = "unpriced"

    items = list(by_run.values())
    next_cursor = None
    if has_more:
        next_cursor = items[-1].recorded_at.isoformat()

    return UsageHistoryResponse(items=items, next_cursor=next_cursor)
