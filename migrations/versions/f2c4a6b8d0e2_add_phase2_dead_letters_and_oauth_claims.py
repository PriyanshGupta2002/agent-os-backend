"""Add Phase 2 outbox dead letters and reclaimable OAuth claims."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f2c4a6b8d0e2"
down_revision: Union[str, Sequence[str], None] = "c3e5a7b9d2f4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "outbox_events",
        sa.Column("dead_lettered_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.drop_index(
        "ix_outbox_events_pending",
        table_name="outbox_events",
        postgresql_where=sa.text("published_at IS NULL"),
    )
    op.create_index(
        "ix_outbox_events_pending",
        "outbox_events",
        ["available_at", "sequence"],
        unique=False,
        postgresql_where=sa.text(
            "published_at IS NULL AND dead_lettered_at IS NULL"
        ),
    )
    op.create_index(
        "ix_outbox_events_dead_lettered_at",
        "outbox_events",
        ["dead_lettered_at"],
        unique=False,
        postgresql_where=sa.text("dead_lettered_at IS NOT NULL"),
    )

    op.add_column(
        "integration_oauth_states",
        sa.Column(
            "orchestration_lease_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "integration_oauth_states",
        sa.Column(
            "orchestration_attempts",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("integration_oauth_states", "orchestration_attempts")
    op.drop_column(
        "integration_oauth_states", "orchestration_lease_expires_at"
    )

    op.drop_index(
        "ix_outbox_events_dead_lettered_at",
        table_name="outbox_events",
    )
    op.drop_index(
        "ix_outbox_events_pending",
        table_name="outbox_events",
        postgresql_where=sa.text(
            "published_at IS NULL AND dead_lettered_at IS NULL"
        ),
    )
    op.create_index(
        "ix_outbox_events_pending",
        "outbox_events",
        ["available_at", "sequence"],
        unique=False,
        postgresql_where=sa.text("published_at IS NULL"),
    )
    op.drop_column("outbox_events", "dead_lettered_at")
