"""Feedback endpoints for assistant messages."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.chat.models import Message
from modules.usage.models import MessageFeedback
from modules.usage.schemas import (
    FeedbackCreate,
    FeedbackResponse,
)

router = APIRouter(prefix="/messages", tags=["Feedback"])


@router.post("/{message_id}/feedback", response_model=FeedbackResponse)
async def create_or_update_feedback(
    message_id: str,
    body: FeedbackCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Create or update feedback for an assistant message.

    One record per authenticated user per assistant message. Subsequent calls
    update the same record.
    """
    try:
        message_uuid = UUID(message_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )

    # Verify ownership: message must belong to a conversation owned by this user.
    result = await db.execute(
        select(Message)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Message.id == message_uuid,
            Conversation.user_id == current_user.id,
            Message.role == "assistant",
        )
    )
    message = result.scalar_one_or_none()
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found or not owned by you",
        )

    # Upsert: one record per (user_id, message_id).
    existing = await db.execute(
        select(MessageFeedback).where(
            MessageFeedback.user_id == current_user.id,
            MessageFeedback.message_id == message_uuid,
        )
    )
    feedback = existing.scalar_one_or_none()

    if feedback is None:
        feedback = MessageFeedback(
            user_id=current_user.id,
            conversation_id=message.conversation_id,
            message_id=message_uuid,
            action=body.action,
            comment=body.comment,
        )
        db.add(feedback)
    else:
        feedback.action = body.action
        feedback.comment = body.comment

    await db.commit()
    await db.refresh(feedback)
    return FeedbackResponse.model_validate(feedback)


@router.get("/{message_id}/feedback", response_model=FeedbackResponse | None)
async def get_feedback(
    message_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get the authenticated user's feedback for a message.

    Returns 404 if the message does not exist or is not owned by the user,
    so no feedback existence leakage occurs.
    """
    try:
        message_uuid = UUID(message_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found",
        )

    result = await db.execute(
        select(MessageFeedback)
        .join(Conversation, MessageFeedback.conversation_id == Conversation.id)
        .where(
            MessageFeedback.message_id == message_uuid,
            MessageFeedback.user_id == current_user.id,
            Conversation.user_id == current_user.id,
        )
    )
    feedback = result.scalar_one_or_none()
    if feedback is None:
        return None
    return FeedbackResponse.model_validate(feedback)
