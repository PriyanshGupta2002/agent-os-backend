import uuid
from datetime import datetime
from typing import Dict, Any, Optional

import sqlalchemy as sa
from sqlalchemy import (
    DateTime,
    String,
    Text,
    Integer,
    func,
    ForeignKey,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class MessageFeedback(Base):
    __tablename__ = "message_feedback"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    action: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )
    comment: Mapped[str] = mapped_column(
        Text,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        sa.UniqueConstraint("user_id", "message_id", name="uq_message_feedback_user_message"),
        sa.Index("ix_message_feedback_conversation", "conversation_id"),
    )


class LlmUsageEvent(Base):
    __tablename__ = "llm_usage_event"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    invocation_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    model: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )
    input_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=True,
    )
    output_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=True,
    )
    cached_input_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=True,
    )
    reasoning_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=True,
    )
    usage_source: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )
    usage_metadata: Mapped[Dict[str, Any]] = mapped_column(
        JSONB,
        nullable=True,
    )
    pricing_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_pricing.id", ondelete="SET NULL"),
        nullable=True,
    )
    estimated_usd: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=True,
    )
    estimated_inr: Mapped[float] = mapped_column(
        sa.Numeric(precision=18, scale=6),
        nullable=True,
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
        sa.UniqueConstraint("invocation_id", name="uq_llm_usage_invocation"),
        sa.Index("ix_llm_usage_user_recorded", "user_id", "recorded_at"),
        sa.Index("ix_llm_usage_conversation", "conversation_id"),
        sa.Index("ix_llm_usage_run", "run_id"),
        sa.Index("ix_llm_usage_message", "message_id"),
    )