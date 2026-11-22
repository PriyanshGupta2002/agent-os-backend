import asyncio
from uuid import UUID
from modules.conversations.models import Conversation
from modules.chat.models import Message
from db.session import AsyncSessionLocal
from modules.chat.services import (
    save_message,
    get_conversation_messages,
)


async def main():
    conversation_id = UUID(input("Enter an existing conversation ID: ").strip())

    async with AsyncSessionLocal() as db:
        # Save user message
        user_message = await save_message(
            db=db,
            conversation_id=conversation_id,
            role="user",
            content="Hello AgentOS!",
        )

        print("User message saved:", user_message.id)

        # Save assistant message
        assistant_message = await save_message(
            db=db,
            conversation_id=conversation_id,
            role="assistant",
            content="Hello! How can I help you?",
        )

        print("Assistant message saved:", assistant_message.id)

        # Fetch conversation history
        messages = await get_conversation_messages(
            db=db,
            conversation_id=conversation_id,
        )

        print("\nConversation history:")

        for message in messages:
            print(f"{message.role}: {message.content}")


if __name__ == "__main__":
    asyncio.run(main())
