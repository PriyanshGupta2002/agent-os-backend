"""Add durable run execution leases and ordered outbox sequencing."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "c3e5a7b9d2f4"
down_revision: Union[str, Sequence[str], None] = "b7c2e4f6a1d8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE SEQUENCE outbox_events_sequence_seq")
    op.add_column(
        "outbox_events",
        sa.Column(
            "sequence",
            sa.BigInteger(),
            server_default=sa.text("nextval('outbox_events_sequence_seq')"),
            nullable=False,
        ),
    )
    op.execute(
        "ALTER SEQUENCE outbox_events_sequence_seq "
        "OWNED BY outbox_events.sequence"
    )

    op.add_column(
        "runs",
        sa.Column("execution_owner", sa.String(length=200), nullable=True),
    )
    op.add_column(
        "runs",
        sa.Column(
            "execution_lease_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "runs",
        sa.Column(
            "execution_heartbeat_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "runs",
        sa.Column(
            "execution_attempt",
            sa.Integer(),
            server_default="0",
            nullable=False,
        ),
    )
    op.add_column(
        "runs",
        sa.Column(
            "execution_payload",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )
    op.create_index(
        "ix_runs_execution_lease",
        "runs",
        ["status", "execution_lease_expires_at"],
        unique=False,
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
        postgresql_where=sa.text("published_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index(
        "ix_outbox_events_pending",
        table_name="outbox_events",
        postgresql_where=sa.text("published_at IS NULL"),
    )
    op.create_index(
        "ix_outbox_events_pending",
        "outbox_events",
        ["available_at", "id"],
        unique=False,
        postgresql_where=sa.text("published_at IS NULL"),
    )
    op.drop_index("ix_runs_execution_lease", table_name="runs")
    op.drop_column("runs", "execution_payload")
    op.drop_column("runs", "execution_attempt")
    op.drop_column("runs", "execution_heartbeat_at")
    op.drop_column("runs", "execution_lease_expires_at")
    op.drop_column("runs", "execution_owner")

    op.execute(
        "ALTER SEQUENCE outbox_events_sequence_seq "
        "OWNED BY NONE"
    )
    op.drop_column("outbox_events", "sequence")
    op.execute("DROP SEQUENCE outbox_events_sequence_seq")
