import json
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.authentication.rate_limit import rate_limit_by_user
from modules.idempotency.http import execute_idempotent_request
from modules.conversations.services import (
    get_conversation,
    ConversationNotFoundError,
)
from modules.agent_protocol.schemas import (
    ApprovalDecisionRequest,
    CommandRequest,
    CommandSuccessResponse,
    PendingApprovalsResponse,
    RunStartResult,
    CancelRunResponse,
    ToolApprovalResponse,
)
from modules.agent_protocol.redis_broker import ReplayGapError

router = APIRouter(
    prefix="/agent-protocol",
    tags=["Agent Protocol"],
)


async def verify_conversation_access(
    db: AsyncSession,
    user_id: UUID,
    thread_id: UUID,
):
    try:
        return await get_conversation(db, user_id, thread_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        ) from exc


@router.post(
    "/threads/{thread_id}/runs",
    response_model=CommandSuccessResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_run(
    thread_id: UUID,
    payload: CommandRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "agent_protocol.run.start",
            limit=20,
            window_seconds=60,
        )
    ),
):
    await verify_conversation_access(
        db,
        current_user.id,
        thread_id,
    )

    async def execute_start_run() -> CommandSuccessResponse:
        idempotency_key = request.headers.get("idempotency-key")
        service_kwargs = {}
        if idempotency_key is not None and idempotency_key.strip():
            service_kwargs = {"db": db, "commit": False}
        try:
            run_id = await request.app.state.agent_protocol_service.start_run(
                thread_id=str(thread_id),
                input_data=payload.params.input,
                user_id=current_user.id,
                request_id=request.headers.get("x-request-id"),
                **service_kwargs,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

        return CommandSuccessResponse(
            id=payload.id,
            result=RunStartResult(
                run_id=str(run_id),
            ),
        )

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="agent_protocol.run.start",
        request_payload={
            "thread_id": str(thread_id),
            "body": payload.model_dump(mode="json"),
        },
        status_code=status.HTTP_202_ACCEPTED,
        execute=execute_start_run,
        resource_id_resolver=lambda response: response.result.run_id,
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.get("/threads/{thread_id}/runs/{run_id}/events")
async def stream_run_events(
    thread_id: UUID,
    run_id: UUID,
    request: Request,
    since: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    await verify_conversation_access(
        db,
        current_user.id,
        thread_id,
    )

    run = await request.app.state.run_manager.get_run(run_id)

    if run is None or run.thread_id != (thread_id):
        raise HTTPException(
            status_code=404,
            detail="Run not found",
        )

    broker = request.app.state.event_broker

    async def event_generator():
        try:
            async for event in broker.subscribe(
                str(thread_id),
                str(run_id),
                since=since,
            ):
                if await request.is_disconnected():
                    break

                event_data = event.model_dump_json(
                    by_alias=True,
                    exclude_none=True,
                )

                yield (f"id: {event.seq}\n" f"data: {event_data}\n\n")

                if (
                    event.method == "lifecycle"
                    and not event.params.namespace
                    and event.params.data.get("event")
                    in {
                        "completed",
                        "failed",
                        "interrupted",
                    }
                ):
                    break

        except ReplayGapError as exc:
            error_data = json.dumps(
                {
                    "error": "replay_gap",
                    "message": str(exc),
                }
            )

            yield f"event: error\ndata: {error_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/threads/{thread_id}/runs/{run_id}/approvals",
    response_model=PendingApprovalsResponse,
)
async def list_run_approvals(
    thread_id: UUID,
    run_id: UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    await verify_conversation_access(
        db,
        current_user.id,
        thread_id,
    )

    try:
        approvals = await request.app.state.agent_protocol_service.list_approvals(
            thread_id=thread_id,
            run_id=run_id,
            user_id=current_user.id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return PendingApprovalsResponse(approvals=approvals)


@router.post(
    "/threads/{thread_id}/runs/{run_id}/approvals/{approval_id}",
    response_model=ToolApprovalResponse,
)
async def resolve_run_approval(
    thread_id: UUID,
    run_id: UUID,
    approval_id: UUID,
    payload: ApprovalDecisionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "agent_protocol.approval.resolve",
            limit=30,
            window_seconds=60,
        )
    ),
):
    await verify_conversation_access(
        db,
        current_user.id,
        thread_id,
    )

    async def execute_resolve_approval() -> ToolApprovalResponse:
        idempotency_key = request.headers.get("idempotency-key")
        service_kwargs = {}
        if idempotency_key is not None and idempotency_key.strip():
            service_kwargs = {"db": db, "commit": False}
        try:
            return await request.app.state.agent_protocol_service.resolve_approval(
                thread_id=thread_id,
                run_id=run_id,
                approval_id=approval_id,
                user_id=current_user.id,
                decision=payload.decision,
                message=payload.message,
                **service_kwargs,
            )
        except ValueError as exc:
            detail = str(exc)
            if detail in {"Run not found", "Approval not found"}:
                status_code = status.HTTP_404_NOT_FOUND
            elif detail in {
                "Invalid approval decision",
                "An answer is required",
                "The approval message is too long",
                "This decision is not allowed for this tool",
            }:
                status_code = status.HTTP_400_BAD_REQUEST
            else:
                status_code = status.HTTP_409_CONFLICT
            raise HTTPException(
                status_code=status_code,
                detail=detail,
            ) from exc

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="agent_protocol.approval.resolve",
        request_payload={
            "thread_id": str(thread_id),
            "run_id": str(run_id),
            "approval_id": str(approval_id),
            "body": payload.model_dump(mode="json"),
        },
        status_code=status.HTTP_200_OK,
        execute=execute_resolve_approval,
        resource_id_resolver=lambda response: response.approval_id,
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.post(
    "/threads/{thread_id}/runs/{run_id}/cancel",
    response_model=CancelRunResponse,
)
async def cancel_run(
    thread_id: UUID,
    run_id: UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "agent_protocol.run.cancel",
            limit=20,
            window_seconds=60,
        )
    ),
):
    await verify_conversation_access(
        db,
        current_user.id,
        thread_id,
    )

    async def execute_cancel_run() -> CancelRunResponse:
        idempotency_key = request.headers.get("idempotency-key")
        service_kwargs = {}
        if idempotency_key is not None and idempotency_key.strip():
            service_kwargs = {"db": db, "commit": False}
        try:
            await request.app.state.agent_protocol_service.cancel_run(
                thread_id=str(thread_id),
                run_id=run_id,
                **service_kwargs,
            )
        except ValueError as exc:
            status_code = (
                status.HTTP_404_NOT_FOUND
                if str(exc) == "Run not found"
                else status.HTTP_409_CONFLICT
            )
            raise HTTPException(
                status_code=status_code,
                detail=str(exc),
            ) from exc

        return CancelRunResponse()

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="agent_protocol.run.cancel",
        request_payload={
            "thread_id": str(thread_id),
            "run_id": str(run_id),
        },
        status_code=status.HTTP_200_OK,
        execute=execute_cancel_run,
        resource_id_resolver=lambda _: run_id,
        **(
            {
                "db": db,
                "after_commit": lambda _: request.app.state.agent_protocol_service.signal_local_cancel(
                    run_id
                ),
            }
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )
