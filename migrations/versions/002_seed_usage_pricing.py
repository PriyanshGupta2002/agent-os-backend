"""seed_usage_pricing

Revision ID: 002_seed_usage_pricing
Revises: 001_feedback_usage_pricing
Create Date: 2026-12-29 16:30:00.000000

"""
from datetime import datetime, timezone
from decimal import Decimal
from typing import Sequence, Union
from uuid import UUID

from alembic import op
import sqlalchemy as sa


revision: str = "002_seed_usage_pricing"
down_revision: Union[str, Sequence[str], None] = "001_feedback_usage_pricing"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


PRICING_IDS = (
    "11111111-1111-4111-8111-111111111111",
    "33333333-3333-4333-8333-333333333333",
    "44444444-4444-4444-8444-444444444444",
)
EXCHANGE_RATE_ID = "22222222-2222-4222-8222-222222222222"
SEED_EFFECTIVE_FROM = datetime(2024, 1, 1, tzinfo=timezone.utc)


def upgrade() -> None:
    """Seed default OpenRouter pricing and USD->INR exchange rate."""
    model_pricing = sa.table(
        "model_pricing",
        sa.column("id", sa.UUID()),
        sa.column("provider", sa.String()),
        sa.column("model", sa.String()),
        sa.column("version", sa.String()),
        sa.column("input_rate", sa.Numeric(18, 6)),
        sa.column("output_rate", sa.Numeric(18, 6)),
        sa.column("cached_input_rate", sa.Numeric(18, 6)),
        sa.column("reasoning_rate", sa.Numeric(18, 6)),
        sa.column("effective_from", sa.DateTime(timezone=True)),
        sa.column("effective_to", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        model_pricing,
        [
            {
                "id": UUID(PRICING_IDS[0]),
                "provider": "openrouter",
                "model": "google/gemini-3.8-flash",
                "version": "seed-2024-01",
                # USD per 1M tokens from OpenRouter model pricing.
                "input_rate": Decimal("0.825"),
                "output_rate": Decimal("4.125"),
                "cached_input_rate": Decimal("0.0825"),
                "reasoning_rate": Decimal("4.125"),
                "effective_from": SEED_EFFECTIVE_FROM,
                "effective_to": None,
            },
            {
                "id": UUID(PRICING_IDS[1]),
                "provider": "openrouter",
                "model": "google/gemini-3.7-flash",
                "version": "seed-2024-01",
                "input_rate": Decimal("0.75"),
                "output_rate": Decimal("3.75"),
                "cached_input_rate": Decimal("0.075"),
                "reasoning_rate": Decimal("3.75"),
                "effective_from": SEED_EFFECTIVE_FROM,
                "effective_to": None,
            },
            {
                "id": UUID(PRICING_IDS[2]),
                "provider": "openrouter",
                "model": "google/gemini-3.1-pro-preview",
                "version": "seed-2024-01",
                "input_rate": Decimal("2.0"),
                "output_rate": Decimal("12.0"),
                "cached_input_rate": Decimal("0.2"),
                "reasoning_rate": Decimal("12.0"),
                "effective_from": SEED_EFFECTIVE_FROM,
                "effective_to": None,
            },
        ],
    )

    exchange_rate = sa.table(
        "exchange_rate",
        sa.column("id", sa.UUID()),
        sa.column("base_currency", sa.String()),
        sa.column("target_currency", sa.String()),
        sa.column("rate", sa.Numeric(18, 6)),
        sa.column("source", sa.String()),
        sa.column("recorded_at", sa.DateTime(timezone=True)),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        exchange_rate,
        [
            {
                "id": UUID(EXCHANGE_RATE_ID),
                "base_currency": "USD",
                "target_currency": "INR",
                "rate": Decimal("93.525357"),
                "source": "seed",
                "recorded_at": SEED_EFFECTIVE_FROM,
                "created_at": SEED_EFFECTIVE_FROM,
            }
        ],
    )


def downgrade() -> None:
    op.execute(
        sa.text(
            f"DELETE FROM exchange_rate WHERE id = '{EXCHANGE_RATE_ID}'"
        )
    )
    for pricing_id in PRICING_IDS:
        op.execute(
            sa.text(f"DELETE FROM model_pricing WHERE id = '{pricing_id}'")
        )
