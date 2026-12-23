from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.authentication.rate_limit import rate_limit_by_user
from modules.idempotency.http import execute_idempotent_request

from modules.conversations.schemas import (
    ConversationCreate,
    ConversationUpdate,
    ConversationResponse,
)
from modules.conversations.services import (
    create_conversation,
    get_user_conversations,
    get_conversation,
    rename_conversation,
    archive_conversation,
    ConversationNotFoundError,
)

from modules.chat.schemas import MessageHistoryResponse, MessageResponse
from modules.chat.services import get_conversation_messages

router = APIRouter(
    prefix="/conversations",
    tags=["Conversations"],
)


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_new_conversation(
    data: ConversationCreate,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limit: None = Depends(
        rate_limit_by_user(
            "conversations.create",
            limit=20,
            window_seconds=60,
        )
    ),
):
    async def execute_create_conversation() -> ConversationResponse:
        idempotency_key = request.headers.get("idempotency-key")
        service_kwargs = {}
        if idempotency_key is not None and idempotency_key.strip():
            service_kwargs = {"commit": False}
        conversation = await create_conversation(
            db=db,
            user_id=current_user.id,
            data=data,
            **service_kwargs,
        )
        return ConversationResponse.model_validate(conversation)

    return await execute_idempotent_request(
        request=request,
        user_id=current_user.id,
        scope="conversations.create",
        request_payload=data.model_dump(mode="json"),
        status_code=status.HTTP_201_CREATED,
        execute=execute_create_conversation,
        resource_id_resolver=lambda response: response.id,
        **(
            {"db": db}
            if request.headers.get("idempotency-key", "").strip()
            else {}
        ),
    )


@router.get(
    "",
    response_model=list[ConversationResponse],
)
async def list_conversations(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return await get_user_conversations(
        db=db,
        user_id=current_user.id,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
async def retrieve_conversation(
    conversation_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        return await get_conversation(
            db=db,
            user_id=current_user.id,
            conversation_id=conversation_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
async def update_conversation(
    conversation_id: UUID,
    request: ConversationUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        return await rename_conversation(
            db=db,
            user_id=current_user.id,
            conversation_id=conversation_id,
            new_title=request.title,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        await archive_conversation(
            db=db,
            user_id=current_user.id,
            conversation_id=conversation_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get(
    "/{conversation_id}/messages",
    response_model=MessageHistoryResponse,
)
async def get_messages(
    conversation_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        conversation = await get_conversation(
            db=db,
            user_id=current_user.id,
            conversation_id=conversation_id,
        )
    except ConversationNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    messages = await get_conversation_messages(
        db=db,
        conversation_id=conversation.id,
    )

    return MessageHistoryResponse(
        messages=[MessageResponse.model_validate(message) for message in messages],
        total=len(messages),
    )
