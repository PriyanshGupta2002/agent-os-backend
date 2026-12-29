"""add_feedback_usage_pricing_tables

Revision ID: 001_feedback_usage_pricing
Revises: f2c4a6b8d0e2
Create Date: 2026-12-23 15:10:22.788717

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = '001_feedback_usage_pricing'
down_revision: Union[str, Sequence[str], None] = 'f2c4a6b8d0e2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # model_pricing table
    op.create_table(
        "model_pricing",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("provider", sa.String(length=100), nullable=False),
        sa.Column("model", sa.String(length=200), nullable=False),
        sa.Column("version", sa.String(length=50), nullable=False),
        sa.Column("input_rate", sa.Numeric(precision=18, scale=6), nullable=False),
        sa.Column("output_rate", sa.Numeric(precision=18, scale=6), nullable=False),
        sa.Column("cached_input_rate", sa.Numeric(precision=18, scale=6), nullable=True),
        sa.Column("reasoning_rate", sa.Numeric(precision=18, scale=6), nullable=True),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_model_pricing_lookup",
        "model_pricing",
        ["provider", "model", "effective_from"],
        unique=False,
    )
    op.create_index(
        "uq_model_pricing_active",
        "model_pricing",
        ["provider", "model", "version"],
        unique=True,
        postgresql_where=sa.text("effective_to IS NULL"),
    )

    # exchange_rate table
    op.create_table(
        "exchange_rate",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("base_currency", sa.String(length=3), nullable=False, server_default="USD"),
        sa.Column("target_currency", sa.String(length=3), nullable=False, server_default="INR"),
        sa.Column("rate", sa.Numeric(precision=18, scale=6), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_exchange_rate_lookup",
        "exchange_rate",
        ["recorded_at"],
        unique=False,
    )

    # message_feedback table
    op.create_table(
        "message_feedback",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("message_id", sa.UUID(), nullable=False),
        sa.Column("action", sa.String(length=20), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), onupdate=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["message_id"], ["messages.id"], ondelete="CASCADE"),
    )
    op.create_index(
        "uq_message_feedback_user_message",
        "message_feedback",
        ["user_id", "message_id"],
        unique=True,
    )
    op.create_index(
        "ix_message_feedback_conversation",
        "message_feedback",
        ["conversation_id"],
        unique=False,
    )

    # llm_usage_event table
    op.create_table(
        "llm_usage_event",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("invocation_id", sa.String(length=100), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("run_id", sa.UUID(), nullable=True),
        sa.Column("message_id", sa.UUID(), nullable=True),
        sa.Column("provider", sa.String(length=100), nullable=False),
        sa.Column("model", sa.String(length=200), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("cached_input_tokens", sa.Integer(), nullable=True),
        sa.Column("reasoning_tokens", sa.Integer(), nullable=True),
        sa.Column("usage_source", sa.String(length=50), nullable=False, server_default="api_response"),
        sa.Column("usage_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("pricing_version_id", sa.UUID(), nullable=True),
        sa.Column("estimated_usd", sa.Numeric(precision=18, scale=6), nullable=True),
        sa.Column("estimated_inr", sa.Numeric(precision=18, scale=6), nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["message_id"], ["messages.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["pricing_version_id"], ["model_pricing.id"], ondelete="SET NULL"),
    )
    op.create_index(
        "uq_llm_usage_invocation",
        "llm_usage_event",
        ["invocation_id"],
        unique=True,
    )
    op.create_index(
        "ix_llm_usage_user_recorded",
        "llm_usage_event",
        ["user_id", "recorded_at"],
        unique=False,
    )
    op.create_index(
        "ix_llm_usage_conversation",
        "llm_usage_event",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_llm_usage_run",
        "llm_usage_event",
        ["run_id"],
        unique=False,
    )
    op.create_index(
        "ix_llm_usage_message",
        "llm_usage_event",
        ["message_id"],
        unique=False,
    )

    # Add run_id to messages table
    op.add_column(
        "messages",
        sa.Column("run_id", sa.UUID(), nullable=True),
    )
    op.create_foreign_key(
        "fk_messages_run_id",
        "messages",
        "runs",
        ["run_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_messages_run_id",
        "messages",
        ["run_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_messages_run_id", table_name="messages")
    op.drop_constraint("fk_messages_run_id", "messages", type_="foreignkey")
    op.drop_column("messages", "run_id")

    op.drop_index("ix_llm_usage_message", table_name="llm_usage_event")
    op.drop_index("ix_llm_usage_run", table_name="llm_usage_event")
    op.drop_index("ix_llm_usage_conversation", table_name="llm_usage_event")
    op.drop_index("ix_llm_usage_user_recorded", table_name="llm_usage_event")
    op.drop_index("uq_llm_usage_invocation", table_name="llm_usage_event")
    op.drop_table("llm_usage_event")

    op.drop_index("ix_message_feedback_conversation", table_name="message_feedback")
    op.drop_index("uq_message_feedback_user_message", table_name="message_feedback")
    op.drop_table("message_feedback")

    op.drop_index("ix_exchange_rate_lookup", table_name="exchange_rate")
    op.drop_table("exchange_rate")

    op.drop_index("uq_model_pricing_active", table_name="model_pricing")
    op.drop_index("ix_model_pricing_lookup", table_name="model_pricing")
    op.drop_table("model_pricing")