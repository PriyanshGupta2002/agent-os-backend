import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.runs.models import Run
from modules.runs.schemas import (
    RecentActivityResponse,
    RecentRunResponse,
    RunActivityListResponse,
)

router = APIRouter(prefix="/runs", tags=["Runs"])


@router.get("", response_model=RunActivityListResponse)
async def list_recent_runs(
    request: Request,
    limit: int = Query(default=10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    result = await db.execute(
        select(Run, Conversation.title)
        .join(Conversation, Run.thread_id == Conversation.id)
        .where(Conversation.user_id == current_user.id)
        .order_by(Run.created_at.desc())
        .limit(limit)
    )

    runs: list[RecentRunResponse] = []
    activities: list[RecentActivityResponse] = []
    broker = request.app.state.event_broker
    run_rows = result.all()
    semaphore = asyncio.Semaphore(
        max(1, settings.redis_recent_activity_concurrency)
    )

    async def list_run_events(run):
        async with semaphore:
            return await broker.list_events(
                str(run.thread_id),
                str(run.id),
                count=500,
            )

    for run, conversation_title in run_rows:
        runs.append(
            RecentRunResponse(
                id=run.id,
                conversation_id=run.thread_id,
                conversation_title=conversation_title,
                status=run.status,
                created_at=run.created_at,
                started_at=run.started_at,
                finished_at=run.finished_at,
                error=run.error,
            )
        )

    events_per_run = await asyncio.gather(
        *(list_run_events(run) for run, _ in run_rows)
    )
    for (run, conversation_title), events in zip(run_rows, events_per_run):
        for event in events:
            if event.method != "lifecycle" or not event.params.namespace:
                continue

            status_value = event.params.data.get("event")
            if not isinstance(status_value, str) or status_value not in {
                "started",
                "completed",
                "failed",
            }:
                continue

            activities.append(
                RecentActivityResponse(
                    id=event.event_id or f"{run.id}:{event.seq}",
                    run_id=run.id,
                    conversation_id=run.thread_id,
                    conversation_title=conversation_title,
                    agent=event.params.namespace[-1],
                    status=status_value,
                    occurred_at=datetime.fromtimestamp(
                        event.params.timestamp / 1000,
                        tz=timezone.utc,
                    ),
                )
            )

    activities.sort(key=lambda activity: activity.occurred_at, reverse=True)

    return RunActivityListResponse(
        runs=runs,
        activities=activities[:limit],
    )
