from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db

from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User

from modules.chat.schemas import ChatRequest, ChatResponse
from modules.chat.services import process_chat

from modules.conversations.services import (
    get_conversation,
    ConversationNotFoundError,
)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        conversation = await get_conversation(
            db=db,
            user_id=current_user.id,
            conversation_id=chat_request.conversation_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        ) from exc

    agent = request.app.state.agent

    response = await process_chat(
        agent=agent,
        message=chat_request.message,
        thread_id=str(conversation.id),
    )

    return ChatResponse(response=response)
