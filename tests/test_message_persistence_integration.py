import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.chat.services import save_message, get_conversation_messages


@pytest.mark.asyncio
async def test_save_and_retrieve_messages(db_session: AsyncSession):
    # Arrange: create a user and conversation
    user = User(
        email="integration-test@example.com",
        hashed_password="test-hash",
    )
    db_session.add(user)
    await db_session.flush()

    conversation = Conversation(
        user_id=user.id,
        title="Integration Test",
    )
    db_session.add(conversation)
    await db_session.flush()

    # Act: persist messages using the real service
    await save_message(
        db=db_session,
        conversation_id=conversation.id,
        role="user",
        content="Hello AgentOS",
    )

    await save_message(
        db=db_session,
        conversation_id=conversation.id,
        role="assistant",
        content="Hello! How can I help?",
    )

    messages = await get_conversation_messages(
        db=db_session,
        conversation_id=conversation.id,
    )

    # Assert
    assert len(messages) == 2

    assert messages[0].role == "user"
    assert messages[0].content == "Hello AgentOS"

    assert messages[1].role == "assistant"
    assert messages[1].content == "Hello! How can I help?"
