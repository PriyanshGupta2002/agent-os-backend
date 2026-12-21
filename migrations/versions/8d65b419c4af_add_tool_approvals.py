"""Add persistent approval records for interrupted tool calls."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "8d65b419c4af"
down_revision: Union[str, Sequence[str], None] = "4f71b8d2a9c3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("partial_response", sa.Text(), nullable=True))
    op.drop_index("uq_active_run_per_thread", table_name="runs")
    op.create_index(
        "uq_active_run_per_thread",
        "runs",
        ["thread_id"],
        unique=True,
        postgresql_where=sa.text(
            "status IN ('pending', 'running', 'waiting_approval')"
        ),
    )
    op.create_table(
        "tool_approvals",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("run_id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("interrupt_id", sa.String(length=200), nullable=False),
        sa.Column("tool_call_id", sa.String(length=200), nullable=False),
        sa.Column("provider", sa.String(length=100), nullable=False),
        sa.Column("integration_id", sa.UUID(), nullable=True),
        sa.Column("integration_name", sa.String(length=120), nullable=True),
        sa.Column("tool_alias", sa.String(length=200), nullable=False),
        sa.Column("tool_name", sa.String(length=200), nullable=False),
        sa.Column("arguments", postgresql.JSONB(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["conversation_id"], ["conversations.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "run_id",
            "interrupt_id",
            name="uq_tool_approval_run_interrupt",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'answered', 'expired', 'failed', 'cancelled')",
            name="ck_tool_approvals_status",
        ),
    )
    op.create_index(
        op.f("ix_tool_approvals_run_id"),
        "tool_approvals",
        ["run_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_tool_approvals_conversation_id"),
        "tool_approvals",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_tool_approvals_user_id"),
        "tool_approvals",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_tool_approvals_status"),
        "tool_approvals",
        ["status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_tool_approvals_status"), table_name="tool_approvals")
    op.drop_index(op.f("ix_tool_approvals_user_id"), table_name="tool_approvals")
    op.drop_index(
        op.f("ix_tool_approvals_conversation_id"),
        table_name="tool_approvals",
    )
    op.drop_index(op.f("ix_tool_approvals_run_id"), table_name="tool_approvals")
    op.drop_table("tool_approvals")
    op.drop_index("uq_active_run_per_thread", table_name="runs")
    op.create_index(
        "uq_active_run_per_thread",
        "runs",
        ["thread_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('pending', 'running')"),
    )
    op.drop_column("runs", "partial_response")
