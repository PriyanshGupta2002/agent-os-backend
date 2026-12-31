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
from modules.usage.services import (
    _compute_cost,
    _usage_fields,
    persist_usage_event,
)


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


def _pricing(*, input_rate=1, output_rate=4, cached_rate=0.5, reasoning_rate=10):
    return ModelPricing(
        provider="test",
        model="test/model",
        version="v1",
        input_rate=input_rate,
        output_rate=output_rate,
        cached_input_rate=cached_rate,
        reasoning_rate=reasoning_rate,
        effective_from=datetime.now(timezone.utc),
    )


def test_compute_cost_output_without_reasoning_tokens():
    usd, inr = _compute_cost(
        _pricing(),
        input_tokens=1000,
        output_tokens=500,
        cached_input_tokens=None,
        reasoning_tokens=None,
        usd_inr=Decimal("100"),
    )
    assert usd == Decimal("0.003")
    assert inr == Decimal("0.3")


def test_compute_cost_reasoning_included_in_output_is_not_double_counted():
    usd, inr = _compute_cost(
        _pricing(),
        input_tokens=0,
        output_tokens=500,
        cached_input_tokens=0,
        reasoning_tokens=100,
        usd_inr=Decimal("100"),
        reasoning_included_in_output=True,
    )
    # 400 regular output * $4/M + 100 reasoning * $10/M.
    assert usd == Decimal("0.0026")
    assert inr == Decimal("0.26")


def test_compute_cost_separately_reported_reasoning_is_added():
    usd, inr = _compute_cost(
        _pricing(),
        input_tokens=0,
        output_tokens=500,
        cached_input_tokens=0,
        reasoning_tokens=100,
        usd_inr=Decimal("100"),
        reasoning_included_in_output=False,
    )
    # 500 output * $4/M + 100 separately reported reasoning * $10/M.
    assert usd == Decimal("0.003")
    assert inr == Decimal("0.3")


def test_compute_cost_missing_null_and_zero_tokens():
    pricing = _pricing()
    missing = _compute_cost(
        pricing,
        input_tokens=None,
        output_tokens=None,
        cached_input_tokens=None,
        reasoning_tokens=None,
        usd_inr=Decimal("100"),
    )
    assert missing == (Decimal("0"), Decimal("0"))
    zero = _compute_cost(
        pricing,
        input_tokens=0,
        output_tokens=0,
        cached_input_tokens=0,
        reasoning_tokens=0,
        usd_inr=Decimal("100"),
    )
    assert zero == (Decimal("0"), Decimal("0"))


def test_usage_fields_preserve_reasoning_accounting_mode():
    included = _usage_fields(
        {
            "input_tokens": 100,
            "output_tokens": 50,
            "input_token_details": {"cache_read": 10},
            "output_token_details": {"reasoning": 20},
        }
    )
    assert included == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cached_input_tokens": 10,
        "reasoning_tokens": 20,
        "reasoning_included_in_output": True,
    }

    separate = _usage_fields(
        {
            "input_tokens": 100,
            "output_tokens": 50,
            "reasoning_tokens": 20,
        }
    )
    assert separate["reasoning_tokens"] == 20
    assert separate["reasoning_included_in_output"] is False

    # Normalized detail wins when both shapes appear; null fields stay None.
    both = _usage_fields(
        {
            "input_tokens": None,
            "output_tokens": 50,
            "output_token_details": {"reasoning": 15},
            "reasoning_tokens": 20,
        }
    )
    assert both["input_tokens"] is None
    assert both["reasoning_tokens"] == 15
    assert both["reasoning_included_in_output"] is True

    empty = _usage_fields({"input_tokens": None, "output_tokens": None})
    assert empty["reasoning_tokens"] is None
    assert empty["reasoning_included_in_output"] is False


@pytest.mark.asyncio
async def test_exact_cost_persists_for_invocation_message_and_dashboard():
    pricing_ids = [uuid4(), uuid4()]
    rate_id = uuid4()
    recorded_at = datetime.now(timezone.utc)
    user_id = None
    conversation_id = None
    run_id = None
    message_id = None
    invocation_ids = [f"inv-{uuid4()}" for _ in range(3)]

    try:
        async with AsyncSessionLocal() as db:
            db.add_all(
                [
                    ModelPricing(
                        id=pricing_ids[0],
                        provider="inc",
                        model="inc/model",
                        version="v1",
                        input_rate=1,
                        output_rate=4,
                        cached_input_rate=0.5,
                        reasoning_rate=10,
                        effective_from=recorded_at - timedelta(days=1),
                    ),
                    ModelPricing(
                        id=pricing_ids[1],
                        provider="sep",
                        model="sep/model",
                        version="v1",
                        input_rate=1,
                        output_rate=4,
                        cached_input_rate=0.5,
                        reasoning_rate=10,
                        effective_from=recorded_at - timedelta(days=1),
                    ),
                    ExchangeRate(
                        id=rate_id,
                        base_currency="USD",
                        target_currency="INR",
                        rate=100,
                        source="test",
                        recorded_at=recorded_at,
                    ),
                ]
            )
            user = User(
                email=f"cost-{uuid4()}@example.com",
                hashed_password="test-password-hash",
            )
            db.add(user)
            await db.flush()
            conversation = Conversation(user_id=user.id, title="Cost")
            db.add(conversation)
            await db.flush()
            run = Run(thread_id=conversation.id, status="completed")
            db.add(run)
            await db.flush()
            message = Message(
                id=uuid4(),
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
            message_id = message.id

        def payload(invocation_id, provider, model, usage_metadata):
            return {
                "invocation_id": invocation_id,
                "run_id": str(run_id),
                "message_id": str(message_id),
                "user_id": str(user_id),
                "conversation_id": str(conversation_id),
                "provider": provider,
                "model": model,
                "usage_source": "api_response",
                "usage_metadata": usage_metadata,
                "recorded_at": recorded_at.isoformat(),
            }

        included_metadata = {
            "input_tokens": 1000,
            "output_tokens": 500,
            "input_token_details": {"cache_read": 100},
            "output_token_details": {"reasoning": 100},
        }
        separate_metadata = {
            "input_tokens": 0,
            "output_tokens": 500,
            "reasoning_tokens": 100,
        }
        zero_metadata = {
            "input_tokens": 0,
            "output_tokens": 0,
            "output_token_details": {"reasoning": 0},
        }
        await persist_usage_event(
            payload(invocation_ids[0], "inc", "inc/model", included_metadata)
        )
        await persist_usage_event(
            payload(invocation_ids[1], "sep", "sep/model", separate_metadata)
        )
        await persist_usage_event(
            payload(invocation_ids[2], "inc", "inc/model", zero_metadata)
        )

        async with AsyncSessionLocal() as db:
            rows = (
                await db.execute(
                    select(LlmUsageEvent)
                    .where(LlmUsageEvent.invocation_id.in_(invocation_ids))
                    .order_by(LlmUsageEvent.invocation_id)
                )
            ).scalars().all()
            by_invocation = {row.invocation_id: row for row in rows}
            assert len(rows) == 3
            assert by_invocation[invocation_ids[0]].pricing_version_id == pricing_ids[0]
            assert by_invocation[invocation_ids[0]].estimated_usd == Decimal("0.00355")
            assert by_invocation[invocation_ids[0]].estimated_inr == Decimal("0.355")
            assert by_invocation[invocation_ids[0]].usage_metadata == included_metadata
            assert by_invocation[invocation_ids[1]].pricing_version_id == pricing_ids[1]
            assert by_invocation[invocation_ids[1]].estimated_usd == Decimal("0.003")
            assert by_invocation[invocation_ids[1]].estimated_inr == Decimal("0.3")
            assert by_invocation[invocation_ids[1]].usage_metadata == separate_metadata
            assert by_invocation[invocation_ids[2]].estimated_usd == Decimal("0")
            assert by_invocation[invocation_ids[2]].estimated_inr == Decimal("0")

            current_user = SimpleNamespace(id=user_id)
            summary = await usage_summary(None, None, db, current_user)
            assert summary.summary.total_estimated_usd == pytest.approx(0.00655)
            assert summary.summary.total_estimated_inr == pytest.approx(0.655)
            assert summary.summary.total_invocations == 3
            assert summary.summary.unpriced_invocations == 0
            assert summary.per_response_average.average_cost_usd == pytest.approx(0.00655)
            assert summary.per_response_average.average_cost_inr == pytest.approx(0.655)
            assert summary.per_response_average.priced_responses == 1

            message = await message_usage(str(message_id), db, current_user)
            assert message.pricing_status == "priced"
            assert message.aggregate_estimated_usd == pytest.approx(0.00655)
            assert message.aggregate_estimated_inr == pytest.approx(0.655)
            assert sorted(
                float(item.estimated_usd) for item in message.invocations
            ) == pytest.approx([0.0, 0.003, 0.00355])
    finally:
        async with AsyncSessionLocal() as db:
            from sqlalchemy import delete

            await db.execute(
                delete(LlmUsageEvent).where(
                    LlmUsageEvent.invocation_id.in_(invocation_ids)
                )
            )
            await db.execute(
                delete(ModelPricing).where(ModelPricing.id.in_(pricing_ids))
            )
            await db.execute(delete(ExchangeRate).where(ExchangeRate.id == rate_id))
            if user_id is not None:
                user = await db.get(User, user_id)
                if user is not None:
                    await db.delete(user)
            await db.commit()
