"""LLM usage ingestion: outbox enqueue + durable persistence."""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import AsyncSessionLocal
from modules.outbox.store import enqueue_outbox_event
from modules.pricing.models import ModelPricing
from modules.pricing.rates import get_latest_usd_inr_rate
from modules.usage.models import LlmUsageEvent

TOKENS_PER_UNIT = Decimal("1000000")


async def enqueue_usage_event(
    db: AsyncSession,
    *,
    dedupe_key: str,
    event_type: str,
    aggregate_type: str,
    aggregate_id: UUID | None,
    payload: dict[str, Any],
) -> None:
    """Enqueue a usage event onto the transactional outbox.

    Uniqueness on dedupe_key makes repeated enqueues a no-op, so retries and
    SSE replays cannot create duplicate usage rows.
    """
    await enqueue_outbox_event(
        db,
        dedupe_key=dedupe_key,
        event_type=event_type,
        aggregate_type=aggregate_type,
        aggregate_id=aggregate_id,
        payload=payload,
    )


def _as_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _usage_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract token counts from an AIMessage usage_metadata block.

    Missing fields stay None (unavailable), never coerced to 0. LangChain's
    normalized contract defines ``output_token_details`` as a breakdown of
    ``output_tokens`` (so reasoning is already included in output). Raw
    provider payloads that only expose top-level ``reasoning_tokens`` are
    treated as separately reported additional output tokens.
    """
    input_details = metadata.get("input_token_details") or {}
    output_details = metadata.get("output_token_details") or {}
    if not isinstance(input_details, dict):
        input_details = {}
    if not isinstance(output_details, dict):
        output_details = {}
    output_tokens = _as_int_or_none(metadata.get("output_tokens"))
    detail_reasoning = _as_int_or_none(output_details.get("reasoning"))
    top_level_reasoning = _as_int_or_none(metadata.get("reasoning_tokens"))
    if detail_reasoning is not None:
        reasoning_tokens = detail_reasoning
        reasoning_included_in_output = output_tokens is not None
    elif top_level_reasoning is not None:
        reasoning_tokens = top_level_reasoning
        reasoning_included_in_output = False
    else:
        reasoning_tokens = None
        reasoning_included_in_output = False
    return {
        "input_tokens": _as_int_or_none(metadata.get("input_tokens")),
        "output_tokens": output_tokens,
        "cached_input_tokens": _as_int_or_none(input_details.get("cache_read")),
        "reasoning_tokens": reasoning_tokens,
        "reasoning_included_in_output": reasoning_included_in_output,
    }


async def _resolve_pricing(
    db: AsyncSession,
    *,
    provider: str,
    model: str,
    recorded_at: datetime,
) -> ModelPricing | None:
    """Find the pricing version in effect at recorded_at for provider/model."""
    result = await db.execute(
        select(ModelPricing)
        .where(
            ModelPricing.provider == provider,
            ModelPricing.model == model,
            ModelPricing.effective_from <= recorded_at,
        )
        .order_by(ModelPricing.effective_from.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


def _compute_cost(
    pricing: ModelPricing,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None,
    reasoning_tokens: int | None,
    usd_inr: Decimal,
    reasoning_included_in_output: bool = True,
) -> tuple[Decimal, Decimal]:
    """Compute USD and INR cost from token counts using Decimal arithmetic.

    Cached input tokens are priced with the cached rate and excluded from the
    regular input rate to avoid double counting. By default reasoning tokens
    are a subset of output tokens (the LangChain normalized contract); pass
    ``reasoning_included_in_output=False`` only when a provider reports
    reasoning separately from output/completion tokens.
    """
    input_rate = Decimal(pricing.input_rate)
    output_rate = Decimal(pricing.output_rate)
    cached_rate = (
        Decimal(pricing.cached_input_rate)
        if pricing.cached_input_rate is not None
        else input_rate
    )
    reasoning_rate = (
        Decimal(pricing.reasoning_rate)
        if pricing.reasoning_rate is not None
        else output_rate
    )

    cached = cached_input_tokens or 0
    uncached_input = (input_tokens or 0) - cached
    if uncached_input < 0:
        uncached_input = 0

    output = max(output_tokens or 0, 0)
    reasoning = max(reasoning_tokens or 0, 0)
    if reasoning_included_in_output:
        billed_reasoning = min(reasoning, output)
        regular_output = output - billed_reasoning
        output_cost = (
            Decimal(regular_output) * output_rate
            + Decimal(billed_reasoning) * reasoning_rate
        )
    else:
        output_cost = (
            Decimal(output) * output_rate
            + Decimal(reasoning) * reasoning_rate
        )

    usd = (
        Decimal(uncached_input) * input_rate
        + Decimal(cached) * cached_rate
        + output_cost
    ) / TOKENS_PER_UNIT
    inr = usd * usd_inr
    return usd, inr


async def _latest_exchange_rate(db: AsyncSession, at: datetime) -> Decimal | None:
    return await get_latest_usd_inr_rate(db, now=at)


async def persist_usage_event(payload: dict[str, Any]) -> None:
    """Persist one usage event. Called by the outbox worker handler.

    Idempotent on invocation_id: a duplicate outbox delivery is a no-op.
    """
    invocation_id = payload.get("invocation_id")
    if not invocation_id or not payload.get("user_id") or not payload.get("conversation_id"):
        return

    raw_metadata = payload.get("usage_metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    fields = _usage_fields(metadata)
    recorded_at = payload.get("recorded_at")
    if isinstance(recorded_at, str):
        try:
            recorded_dt = datetime.fromisoformat(recorded_at)
        except ValueError:
            recorded_dt = datetime.now(timezone.utc)
    else:
        recorded_dt = datetime.now(timezone.utc)
    if recorded_dt.tzinfo is None:
        recorded_dt = recorded_dt.replace(tzinfo=timezone.utc)

    provider = payload.get("provider") or "openrouter"
    model = payload.get("model") or "unknown"

    async with AsyncSessionLocal() as db:
        pricing = await _resolve_pricing(
            db,
            provider=provider,
            model=model,
            recorded_at=recorded_dt,
        )

        pricing_version_id = None
        estimated_usd = None
        estimated_inr = None
        has_usage = any(
            fields[name] is not None
            for name in (
                "input_tokens",
                "output_tokens",
                "cached_input_tokens",
                "reasoning_tokens",
            )
        )
        if pricing is not None and has_usage:
            usd_inr = await _latest_exchange_rate(db, recorded_dt)
            if usd_inr is not None:
                estimated_usd, estimated_inr = _compute_cost(
                    pricing,
                    input_tokens=fields["input_tokens"],
                    output_tokens=fields["output_tokens"],
                    cached_input_tokens=fields["cached_input_tokens"],
                    reasoning_tokens=fields["reasoning_tokens"],
                    usd_inr=usd_inr,
                    reasoning_included_in_output=fields[
                        "reasoning_included_in_output"
                    ],
                )
                pricing_version_id = pricing.id
            else:
                # Pricing exists but no exchange rate: still priced in USD.
                usd, _ = _compute_cost(
                    pricing,
                    input_tokens=fields["input_tokens"],
                    output_tokens=fields["output_tokens"],
                    cached_input_tokens=fields["cached_input_tokens"],
                    reasoning_tokens=fields["reasoning_tokens"],
                    usd_inr=Decimal("0"),
                    reasoning_included_in_output=fields[
                        "reasoning_included_in_output"
                    ],
                )
                estimated_usd = usd
                pricing_version_id = pricing.id

        await db.execute(
            pg_insert(LlmUsageEvent)
            .values(
                id=uuid4(),
                invocation_id=invocation_id,
                user_id=UUID(str(payload["user_id"])),
                conversation_id=UUID(str(payload["conversation_id"])),
                run_id=UUID(str(payload["run_id"])) if payload.get("run_id") else None,
                message_id=UUID(str(payload["message_id"])) if payload.get("message_id") else None,
                provider=provider,
                model=model,
                input_tokens=fields["input_tokens"],
                output_tokens=fields["output_tokens"],
                cached_input_tokens=fields["cached_input_tokens"],
                reasoning_tokens=fields["reasoning_tokens"],
                usage_source=payload.get("usage_source") or "api_response",
                usage_metadata=metadata,
                pricing_version_id=pricing_version_id,
                estimated_usd=estimated_usd,
                estimated_inr=estimated_inr,
                recorded_at=recorded_dt,
            )
            .on_conflict_do_nothing(index_elements=["invocation_id"])
        )
        await db.commit()
