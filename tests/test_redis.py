import asyncio

import redis.asyncio as redis

from core.config import settings


async def main():
    client = redis.from_url(settings.redis_url)

    try:
        response = await client.ping()
        print("Redis connection:", response)
    finally:
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
