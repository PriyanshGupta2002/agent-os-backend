import os
import sys
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql+asyncpg://agentos_test:test_password@localhost:5433/agentos_test",
)


@pytest_asyncio.fixture
async def eval_db_session():
    engine = create_async_engine(TEST_DATABASE_URL, pool_pre_ping=True)
    try:
        connection = await engine.connect()
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"test database unavailable: {type(exc).__name__}")
    transaction = await connection.begin()
    session_factory = async_sessionmaker(
        bind=connection,
        class_=AsyncSession,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    try:
        async with session_factory() as session:
            yield session
    finally:
        await transaction.rollback()
        await connection.close()
        await engine.dispose()
