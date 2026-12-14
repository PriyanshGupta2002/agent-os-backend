import asyncio
import os

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text
from redis.asyncio import Redis
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

load_dotenv()


async def test_postgres():
    print("\nTesting PostgreSQL...")

    url = os.environ["DATABASE_URL"]

    parts = urlsplit(url)
    params = dict(parse_qsl(parts.query))

    # asyncpg does not accept these URL parameters
    params.pop("sslmode", None)
    params.pop("channel_binding", None)

    clean_url = urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(params),
            parts.fragment,
        )
    )

    engine = create_async_engine(
        clean_url,
        connect_args={"ssl": True},
    )

    try:
        async with engine.connect() as connection:
            result = await connection.execute(text("SELECT 1"))
            print("PostgreSQL connected:", result.scalar())

    except Exception as e:
        print("PostgreSQL failed:", type(e).__name__, str(e))

    finally:
        await engine.dispose()


async def test_redis():
    print("\nTesting Redis...")
    redis = Redis.from_url(
        os.environ["REDIS_URL"],
        decode_responses=True,
    )

    try:
        response = await redis.ping()
        print("Redis connected:", response)

        await redis.set("agentos_connection_test", "working", ex=60)
        value = await redis.get("agentos_connection_test")
        print("Redis read/write:", value)
    except Exception as e:
        print("Redis failed:", type(e).__name__, str(e))
    finally:
        await redis.aclose()


async def main():
    await test_postgres()
    await test_redis()


if __name__ == "__main__":
    asyncio.run(main())
