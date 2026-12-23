from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.authentication.rate_limit import rate_limit_by_user
from modules.idempotency.http import execute_idempotent_request
from modules.outbox.events import GITHUB_OAUTH_COMPLETE_EVENT
from modules.outbox.store import enqueue_outbox_event
from modules.integrations.schemas import (
    IntegrationResponse,
    IntegrationCreate,
    McpOAuthAttemptResponse,
)
from modules.integrations.service import (
    list_user_integrations,
    create_user_integration,
    get_user_integration_details,
    discover_user_integration_tools,
    delete_user_integration,
    create_pending_github_connection,
    complete_github_mcp_oauth,
    prepare_github_reconnect,
)
from modules.integrations.oauth_service import (
    get_mcp_oauth_attempt,
    create_mcp_oauth_attempt,
    save_mcp_oauth_callback,
)

router = APIRouter(
    prefix="/integrations",
    tags=["Integrations"],
)


@router.get(
    "",
    response_model=list[IntegrationResponse],
)
async def get_integrations(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    integrations = await list_user_integrations(
        db=db,
        user_id=current_user.id,
    )

    return integrations


@router.post(
    "",
    response_model=IntegrationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_integration(
    data: IntegrationCreate,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "integrations.create",
            limit=20,
            window_seconds=60,
        )
    ),
):
    async def execute_create_integration() -> IntegrationResponse:
        idempotency_key = request.headers.get("idempotency-key")
        service_kwargs = {}
        if idempotency_key is not None and idempotency_key.strip():
            service_kwargs = {"commit": False}
        try:
            integration = await create_user_integration(
                db=db,
                user_id=current_user.id,
                data=data.model_dump(),
                redis=request.app.state.redis,
                **service_kwargs,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return IntegrationResponse.model_validate(integration)

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="integrations.create",
        request_payload=data.model_dump(mode="json"),
        status_code=status.HTTP_201_CREATED,
        execute=execute_create_integration,
        resource_id_resolver=lambda response: response.id,
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.get(
    "/{integration_id}",
    response_model=IntegrationResponse,
)
async def get_integration(
    integration_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        return await get_user_integration_details(
            db=db,
            user_id=current_user.id,
            connection_id=integration_id,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get("/{integration_id}/tools")
async def get_integration_tools(
    integration_id: UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "integrations.tools.get",
            limit=10,
            window_seconds=60,
        )
    ),
):
    try:
        tools = await discover_user_integration_tools(
            db=db,
            user_id=current_user.id,
            connection_id=integration_id,
            redis=request.app.state.redis,
        )

        return {
            "integration_id": str(integration_id),
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in tools
            ],
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{integration_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_integration(
    integration_id: UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "integrations.delete",
            limit=20,
            window_seconds=60,
        )
    ),
):
    async def execute_delete_integration() -> None:
        idempotency_key = request.headers.get("idempotency-key")
        service_kwargs = {}
        if idempotency_key is not None and idempotency_key.strip():
            service_kwargs = {"commit": False}
        try:
            await delete_user_integration(
                db=db,
                user_id=current_user.id,
                connection_id=integration_id,
                redis=request.app.state.redis,
                **service_kwargs,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="integrations.delete",
        request_payload={"integration_id": str(integration_id)},
        status_code=status.HTTP_204_NO_CONTENT,
        execute=execute_delete_integration,
        resource_id_resolver=lambda _: integration_id,
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.get(
    "/oauth/attempts/{attempt_id}",
    response_model=McpOAuthAttemptResponse,
)
async def get_oauth_attempt(
    attempt_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        return await get_mcp_oauth_attempt(
            db=db,
            user_id=current_user.id,
            attempt_id=attempt_id,
        )

    except ValueError as exc:
        if str(exc) == "OAuth attempt not found":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve OAuth attempt",
        ) from exc


@router.post(
    "/github/connect",
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_github_oauth(
    background_tasks: BackgroundTasks,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "integrations.github.connect",
            limit=10,
            window_seconds=60,
        )
    ),
):
    async def execute_start_github_oauth() -> dict:
        try:
            idempotency_key = request.headers.get("idempotency-key")
            keyed = idempotency_key is not None and idempotency_key.strip()
            # 1. Create or reuse pending GitHub connection.
            connection = await create_pending_github_connection(
                db=db,
                user_id=current_user.id,
                **({"commit": False} if keyed else {}),
            )

            # 2. Create OAuth attempt.
            attempt_id = await create_mcp_oauth_attempt(
                user_id=current_user.id,
                integration_id=connection.id,
                **({"db": db, "commit": False} if keyed else {}),
            )

            # 3. Start OAuth handshake in background.
            if keyed:
                await enqueue_outbox_event(
                    db,
                    dedupe_key=f"github.oauth.complete:{attempt_id}",
                    event_type=GITHUB_OAUTH_COMPLETE_EVENT,
                    aggregate_type="integration",
                    aggregate_id=connection.id,
                    payload={
                        "user_id": str(current_user.id),
                        "integration_id": str(connection.id),
                        "attempt_id": str(attempt_id),
                    },
                )
            else:
                background_tasks.add_task(
                    complete_github_mcp_oauth,
                    user_id=current_user.id,
                    integration_id=connection.id,
                    attempt_id=attempt_id,
                    redis=request.app.state.redis,
                )

            return {
                "integration_id": str(connection.id),
                "attempt_id": str(attempt_id),
                "status": "pending",
            }

        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="integrations.github.connect",
        request_payload={"user_id": str(current_user.id)},
        status_code=status.HTTP_202_ACCEPTED,
        execute=execute_start_github_oauth,
        resource_id_resolver=lambda response: response["integration_id"],
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.post(
    "/{integration_id}/github/reconnect",
    status_code=status.HTTP_202_ACCEPTED,
)
async def reconnect_github(
    integration_id: UUID,
    background_tasks: BackgroundTasks,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "integrations.github.reconnect",
            limit=10,
            window_seconds=60,
        )
    ),
):
    async def execute_reconnect_github() -> dict:
        try:
            idempotency_key = request.headers.get("idempotency-key")
            keyed = idempotency_key is not None and idempotency_key.strip()
            connection = await prepare_github_reconnect(
                db=db,
                user_id=current_user.id,
                integration_id=integration_id,
                redis=request.app.state.redis,
                **({"commit": False} if keyed else {}),
            )
            attempt_id = await create_mcp_oauth_attempt(
                user_id=current_user.id,
                integration_id=connection.id,
                **({"db": db, "commit": False} if keyed else {}),
            )
            if keyed:
                await enqueue_outbox_event(
                    db,
                    dedupe_key=f"github.oauth.complete:{attempt_id}",
                    event_type=GITHUB_OAUTH_COMPLETE_EVENT,
                    aggregate_type="integration",
                    aggregate_id=connection.id,
                    payload={
                        "user_id": str(current_user.id),
                        "integration_id": str(connection.id),
                        "attempt_id": str(attempt_id),
                    },
                )
            else:
                background_tasks.add_task(
                    complete_github_mcp_oauth,
                    user_id=current_user.id,
                    integration_id=connection.id,
                    attempt_id=attempt_id,
                    redis=request.app.state.redis,
                )
            return {
                "integration_id": str(connection.id),
                "attempt_id": str(attempt_id),
                "status": "pending",
            }
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="integrations.github.reconnect",
        request_payload={"integration_id": str(integration_id)},
        status_code=status.HTTP_202_ACCEPTED,
        execute=execute_reconnect_github,
        resource_id_resolver=lambda response: response["integration_id"],
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.get("/github/oauth/callback")
async def github_oauth_callback(
    state: str = Query(...),
    code: str | None = Query(None),
    error: str | None = Query(None),
    iss: str | None = Query(None),
):
    try:
        await save_mcp_oauth_callback(
            state=state,
            code=code,
            error=error,
            iss=iss,
        )

        return {
            "status": "callback_received",
            "message": "GitHub authorization response received.",
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
