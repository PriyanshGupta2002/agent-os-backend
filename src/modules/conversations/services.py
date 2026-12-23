from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modules.conversations.models import Conversation
from modules.conversations.schemas import ConversationCreate


class ConversationNotFoundError(Exception):
    pass


async def create_conversation(
    db: AsyncSession,
    user_id: UUID,
    data: ConversationCreate,
    commit: bool = True,
) -> Conversation:

    conversation = Conversation(
        user_id=user_id,
        title=data.title.strip(),
    )

    db.add(conversation)
    if commit:
        await db.commit()
    else:
        await db.flush()
    await db.refresh(conversation)

    return conversation


async def get_user_conversations(
    db: AsyncSession,
    user_id: UUID,
) -> list[Conversation]:

    result = await db.execute(
        select(Conversation)
        .where(
            Conversation.user_id == user_id,
            Conversation.is_archived.is_(False),
        )
        .order_by(Conversation.updated_at.desc())
    )

    return list(result.scalars().all())


async def get_conversation(
    db: AsyncSession,
    user_id: UUID,
    conversation_id: UUID,
) -> Conversation:

    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
            Conversation.is_archived.is_(False),
        )
    )

    conversation = result.scalar_one_or_none()

    if conversation is None:
        raise ConversationNotFoundError("Conversation not found")

    return conversation


async def rename_conversation(
    db: AsyncSession,
    user_id: UUID,
    conversation_id: UUID,
    new_title: str,
) -> Conversation:

    conversation = await get_conversation(db, user_id, conversation_id)

    conversation.title = new_title.strip()

    await db.commit()
    await db.refresh(conversation)

    return conversation


async def archive_conversation(
    db: AsyncSession,
    user_id: UUID,
    conversation_id: UUID,
) -> None:

    conversation = await get_conversation(db, user_id, conversation_id)

    conversation.is_archived = True

    await db.commit()
