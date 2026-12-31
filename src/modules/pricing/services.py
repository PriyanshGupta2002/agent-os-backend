"""Pricing and cost calculation services."""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modules.pricing.models import ModelPricing
from modules.usage.services import _compute_cost, _latest_exchange_rate


async def get_pricing_version(
    provider: str,
    model: str,
    db: AsyncSession,
) -> Optional[ModelPricing]:
    """Get active pricing version for a provider/model."""
    result = await db.execute(
        select(ModelPricing)
        .where(
            ModelPricing.provider == provider,
            ModelPricing.model == model,
            ModelPricing.effective_to.is_(None),
        )
        .order_by(ModelPricing.effective_from.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def calculate_cost(
    provider: str,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None,
    reasoning_tokens: int | None,
    db: AsyncSession,
    *,
    reasoning_included_in_output: bool = True,
) -> tuple[Optional[str], Optional[float], Optional[float]]:
    """Calculate cost from usage data using the active pricing version."""
    pricing_version = await get_pricing_version(provider, model, db)
    if not pricing_version:
        return (None, None, None)

    usd_inr = await _latest_exchange_rate(db, datetime.now(timezone.utc))
    usd, inr = _compute_cost(
        pricing_version,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        reasoning_tokens=reasoning_tokens,
        usd_inr=usd_inr or Decimal("0"),
        reasoning_included_in_output=reasoning_included_in_output,
    )
    return (
        str(pricing_version.id),
        float(usd),
        float(inr) if usd_inr is not None else None,
    )
