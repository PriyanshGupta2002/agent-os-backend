import asyncio
from uuid import uuid4

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from core.config import settings
from agents.supervisor import create_agent
from modules.chat.services import stream_chat


async def main():
    async with AsyncPostgresSaver.from_conn_string(
        settings.langgraph_database_url
    ) as checkpointer:

        await checkpointer.setup()

        agent = create_agent(checkpointer)

        # Fresh thread for an isolated test
        thread_id = str(uuid4())

        print(f"\nThread ID: {thread_id}\n")
        print("Starting agent...\n")

        async for event in stream_chat(
            agent=agent,
            message="Research the latest developments in AI agents and summarize them.",
            thread_id=thread_id,
        ):
            print(event)


if __name__ == "__main__":
    asyncio.run(main())
