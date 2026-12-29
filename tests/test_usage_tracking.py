from datetime import datetime, timedelta, timezone
from decimal import Decimal
import io
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from db.session import AsyncSessionLocal
from modules.authentication.models import User
from modules.chat.models import Message
from modules.chat.services import extract_usage_payload
from modules.conversations.models import Conversation
from modules.pricing.models import ExchangeRate, ModelPricing
from modules.pricing.rates import fetch_latest_usd_inr_rate
from modules.runs.models import Run
from modules.usage.models import LlmUsageEvent
from modules.usage.router import message_usage, usage_summary
from modules.usage.services import persist_usage_event


@pytest.mark.asyncio
async def test_fetch_latest_usd_inr_rate_reads_public_api(monkeypatch):
    payload = json.dumps({"result": "success", "rates": {"INR": 93.525357}}).encode()

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "modules.pricing.rates.urlopen",
        lambda request, timeout: FakeResponse(payload),
    )

    assert await fetch_latest_usd_inr_rate() == Decimal("93.525357")


def test_extract_usage_payload_reads_langchain_chat_model_event():
    output = SimpleNamespace(
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 500,
            "input_token_details": {"cache_read": 100},
            "output_token_details": {"reasoning": 50},
        },
        response_metadata={"model_name": "google/gemini-3.8-flash"},
    )

    payload = extract_usage_payload(
        "langgraph-run-id",
        {"output": output, "input": []},
        {
            "ls_provider": "openrouter",
            "ls_model_name": "google/gemini-3.8-flash",
        },
    )

    assert payload is not None
    assert payload["provider"] == "openrouter"
    assert payload["model"] == "google/gemini-3.8-flash"
    assert payload["usage_metadata"]["input_tokens"] == 1000
    assert payload["usage_metadata"]["output_tokens"] == 500
    assert payload["invocation_id"]
    assert payload["recorded_at"]


@pytest.mark.asyncio
async def test_persist_usage_event_prices_usage_and_is_idempotent():
    pricing_id = uuid4()
    rate_id = uuid4()
    model = f"test/model-{uuid4()}"
    recorded_at = datetime.now(timezone.utc)
    user_id = uuid4()
    conversation_id = uuid4()
    run_id = uuid4()
    message_id = uuid4()
    invocation_id = f"inv-{uuid4()}"

    async with AsyncSessionLocal() as db:
        db.add(
            ModelPricing(
                id=pricing_id,
                provider="testprovider",
                model=model,
                version="test-v1",
                input_rate=1,
                output_rate=2,
                cached_input_rate=0.5,
                reasoning_rate=2,
                effective_from=recorded_at - timedelta(days=1),
                effective_to=None,
            )
        )
        db.add(
            ExchangeRate(
                id=rate_id,
                base_currency="USD",
                target_currency="INR",
                rate=100,
                source="test",
                recorded_at=recorded_at,
            )
        )
        user = User(
            email=f"usage-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()
        conversation = Conversation(user_id=user.id, title="Usage")
        db.add(conversation)
        await db.flush()
        run = Run(thread_id=conversation.id, status="completed")
        db.add(run)
        await db.flush()
        message = Message(
            id=message_id,
            conversation_id=conversation.id,
            role="assistant",
            content="answer",
            run_id=run.id,
        )
        db.add(message)
        await db.commit()
        user_id = user.id
        conversation_id = conversation.id
        run_id = run.id

    payload = {
        "invocation_id": invocation_id,
        "run_id": str(run_id),
        "user_id": str(user_id),
        "conversation_id": str(conversation_id),
        "provider": "testprovider",
        "model": model,
        "usage_source": "api_response",
        "usage_metadata": {
            "input_tokens": 1000,
            "output_tokens": 500,
            "input_token_details": {"cache_read": 100},
            "output_token_details": {"reasoning": 50},
        },
        "recorded_at": recorded_at.isoformat(),
    }

    try:
        await persist_usage_event(payload)
        await persist_usage_event(payload)

        async with AsyncSessionLocal() as db:
            rows = (
                await db.execute(
                    select(LlmUsageEvent).where(
                        LlmUsageEvent.invocation_id == invocation_id
                    )
                )
            ).scalars().all()
            assert len(rows) == 1
            row = rows[0]
            assert row.pricing_version_id == pricing_id
            assert row.estimated_usd is not None
            assert row.estimated_inr == row.estimated_usd * 100

            current_user = SimpleNamespace(id=user_id)
            summary = await usage_summary(None, None, db, current_user)
            assert summary.summary.total_invocations == 1
            assert summary.summary.unpriced_invocations == 0
            assert summary.summary.total_estimated_usd > 0
            assert summary.per_response_average.priced_responses == 1
            assert summary.per_response_average.unpriced_responses == 0
            assert summary.per_response_average.average_cost_usd > 0

            usage = await message_usage(str(message_id), db, current_user)
            assert usage.usage_available is True
            assert usage.pricing_status == "priced"
            assert usage.aggregate_estimated_usd > 0
    finally:
        async with AsyncSessionLocal() as db:
            from sqlalchemy import delete

            await db.execute(
                delete(LlmUsageEvent).where(
                    LlmUsageEvent.invocation_id == invocation_id
                )
            )
            await db.execute(
                delete(ModelPricing).where(ModelPricing.id == pricing_id)
            )
            await db.execute(
                delete(ExchangeRate).where(ExchangeRate.id == rate_id)
            )
            user = await db.get(User, user_id)
            if user is not None:
                await db.delete(user)
            await db.commit()
