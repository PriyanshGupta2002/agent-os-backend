from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from modules.chat.router import router as chat_router
from modules.authentication.router import router as auth_router
from modules.conversations.router import router as conversations_router
from modules.integrations.router import router as integrations_router
from modules.agent_protocol.router import router as agent_protocol_router
from modules.runs.router import router as runs_router
from modules.usage.router import router as usage_router
from modules.feedback.router import router as feedback_router
from contextlib import asynccontextmanager

from fastapi import FastAPI

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import AsyncPostgresStore

from core.config import settings
from agents.supervisor import create_agent
from modules.memory.service import ensure_store_schema
from modules.privacy.service import install_log_redaction_filter

from redis.asyncio import from_url

from modules.agent_protocol.redis_broker import RedisEventBroker
from modules.agent_protocol.services import AgentProtocolService
from modules.runs.manager import RunManager

from modules.agent_protocol.router import router as agent_protocol_router
from modules.runs.router import router as runs_router
from modules.outbox.handlers import build_outbox_dispatcher
from modules.outbox.worker import OutboxWorker
from modules.runs.recovery import RunRecoveryWorker
from modules.idempotency.service import (
    IdempotencyConflictError,
    IdempotencyInProgressError,
)


install_log_redaction_filter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    install_log_redaction_filter()
    if not settings.redis_url:
        raise RuntimeError("REDIS_URL is not configured")

    async with AsyncPostgresSaver.from_conn_string(
        settings.langgraph_database_url
    ) as checkpointer:

        await checkpointer.setup()

        async with AsyncPostgresStore.from_conn_string(
            settings.langgraph_database_url
        ) as store:
            await ensure_store_schema(store)
            app.state.store = store
            app.state.agent = create_agent(checkpointer, store=store)

            redis_client = from_url(
                settings.redis_url,
                decode_responses=True,
            )

            try:
                app.state.redis = redis_client

                app.state.event_broker = RedisEventBroker(redis_client)

                app.state.run_manager = RunManager()

                app.state.agent_protocol_service = AgentProtocolService(
                    app.state.agent,
                    app.state.run_manager,
                    app.state.event_broker,
                    checkpointer=checkpointer,
                    redis=redis_client,
                    outbox_enabled=True,
                    store=store,
                )

                outbox_dispatcher = build_outbox_dispatcher(
                    agent_protocol_service=app.state.agent_protocol_service,
                    run_manager=app.state.run_manager,
                    event_broker=app.state.event_broker,
                    redis=redis_client,
                )
                outbox_worker = OutboxWorker(outbox_dispatcher)
                app.state.outbox_dispatcher = outbox_dispatcher
                app.state.outbox_worker = outbox_worker
                outbox_worker.start()

                run_recovery_worker = RunRecoveryWorker(
                    app.state.run_manager,
                    app.state.agent_protocol_service,
                )
                app.state.run_recovery_worker = run_recovery_worker
                run_recovery_worker.start()

                try:
                    yield
                finally:
                    await run_recovery_worker.stop()
                    await outbox_worker.stop()
                    await app.state.run_manager.stop()

            finally:
                await redis_client.aclose()


# Note: currently unreachable through execute_idempotent_request, which converts
# these errors to HTTPException (with Retry-After header) in idempotency/http.py.
# Kept as a safety net for any future direct callers that let them escape; if a
# caller ever does, add the Retry-After header here to match http.py.
async def idempotency_in_progress_handler(request, exc: IdempotencyInProgressError):
    return JSONResponse(
        status_code=409,
        content={
            "detail": str(exc),
            "error_code": "idempotency_in_progress",
            "retry_after": exc.retry_after_seconds,
        },
    )


async def idempotency_conflict_handler(request, exc: IdempotencyConflictError):
    return JSONResponse(
        status_code=409,
        content={
            "detail": str(exc),
            "error_code": "idempotency_payload_mismatch",
        },
    )


app = FastAPI(
    title="AgentOS API",
    description="Agentic AI application backend",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(IdempotencyInProgressError, idempotency_in_progress_handler)
app.add_exception_handler(IdempotencyConflictError, idempotency_conflict_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(chat_router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")


app.include_router(
    conversations_router,
    prefix="/api/v1",
)
app.include_router(agent_protocol_router, prefix="/api/v1")
app.include_router(runs_router, prefix="/api/v1")
app.include_router(integrations_router, prefix="/api/v1")
app.include_router(usage_router, prefix="/api/v1")
app.include_router(feedback_router, prefix="/api/v1")


@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "AgentOS API",
    }
