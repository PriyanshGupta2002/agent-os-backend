"""Latest USD -> INR exchange rate lookup with a free public API."""

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
from urllib.request import Request, urlopen
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from modules.pricing.models import ExchangeRate

logger = logging.getLogger(__name__)

USD_INR_RATE_URL = "https://open.er-api.com/v6/latest/USD"
RATE_MAX_AGE = timedelta(hours=6)
RATE_FETCH_TIMEOUT_SECONDS = 5

_fetch_lock = asyncio.Lock()


def _fetch_rate_sync() -> dict:
    request = Request(
        USD_INR_RATE_URL,
        headers={"User-Agent": "AgentOS/0.1"},
    )
    with urlopen(request, timeout=RATE_FETCH_TIMEOUT_SECONDS) as response:
        return json.load(response)


async def fetch_latest_usd_inr_rate() -> Decimal | None:
    """Fetch the current USD -> INR rate from open.er-api.com (free, no key)."""
    try:
        payload = await asyncio.to_thread(_fetch_rate_sync)
    except Exception as exc:
        logger.warning(
            "exchange_rate.fetch_failed error_type=%s",
            type(exc).__name__,
        )
        return None

    rates = payload.get("rates") if isinstance(payload, dict) else None
    if not isinstance(rates, dict):
        return None

    try:
        rate = Decimal(str(rates.get("INR")))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not rate.is_finite() or rate <= 0:
        return None
    return rate


def _is_fresh(recorded_at: datetime, now: datetime) -> bool:
    if recorded_at.tzinfo is None:
        recorded_at = recorded_at.replace(tzinfo=timezone.utc)
    return (now - recorded_at) < RATE_MAX_AGE


async def get_latest_usd_inr_rate(
    db: AsyncSession,
    *,
    now: datetime | None = None,
) -> Decimal | None:
    """Return a fresh USD -> INR rate, fetching from the public API when stale.

    Falls back to the newest stored rate when the external API is unavailable.
    """
    current = now or datetime.now(timezone.utc)

    async def latest_row() -> ExchangeRate | None:
        result = await db.execute(
            select(ExchangeRate)
            .where(
                ExchangeRate.base_currency == "USD",
                ExchangeRate.target_currency == "INR",
            )
            .order_by(ExchangeRate.recorded_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    latest = await latest_row()
    if latest is not None and _is_fresh(latest.recorded_at, current):
        return Decimal(latest.rate)

    async with _fetch_lock:
        latest = await latest_row()
        if latest is not None and _is_fresh(latest.recorded_at, current):
            return Decimal(latest.rate)

        fetched = await fetch_latest_usd_inr_rate()
        if fetched is not None:
            db.add(
                ExchangeRate(
                    id=uuid4(),
                    base_currency="USD",
                    target_currency="INR",
                    rate=fetched,
                    source="open.er-api.com",
                    recorded_at=current,
                )
            )
            await db.flush()
            return fetched

        if latest is not None:
            return Decimal(latest.rate)
        return None
