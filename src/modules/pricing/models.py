import uuid
import sqlalchemy as sa
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    DateTime,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class ModelPricing(Base):
    __tablename__ = "model_pricing"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    model: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )
    version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )
    input_rate: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=False,
    )
    output_rate: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=False,
    )
    cached_input_rate: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=True,
    )
    reasoning_rate: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=True,
    )
    effective_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    effective_to: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    __table_args__ = (
        sa.UniqueConstraint("provider", "model", "version", "effective_from", name="uq_model_pricing_active"),
        sa.Index("ix_model_pricing_lookup", "provider", "model", "effective_from"),
    )


class ExchangeRate(Base):
    __tablename__ = "exchange_rate"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    base_currency: Mapped[str] = mapped_column(
        String(3),
        nullable=False,
        server_default="USD",
    )
    target_currency: Mapped[str] = mapped_column(
        String(3),
        nullable=False,
        server_default="INR",
    )
    rate: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=False,
    )
    source: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    __table_args__ = (
        sa.UniqueConstraint("base_currency", "target_currency", "recorded_at", name="uq_exchange_rate_lookup"),
        sa.Index("ix_exchange_rate_lookup", "recorded_at"),
    )