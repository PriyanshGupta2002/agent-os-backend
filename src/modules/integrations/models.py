import uuid
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base


class IntegrationConnection(Base):
    __tablename__ = "integration_connections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    provider: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    name: Mapped[str] = mapped_column(
        String(120),
        nullable=False,
    )

    server_url: Mapped[str] = mapped_column(
        String(2048),
        nullable=False,
    )

    auth_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="none",
    )

    credentials_encrypted: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
        index=True,
    )

    last_connected_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    refresh_token_encrypted = mapped_column(Text, nullable=True)

    access_token_expires_at = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    refresh_token_expires_at = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    scopes = mapped_column(Text, nullable=True)

    provider_account_id = mapped_column(String(100), nullable=True)
    provider_account_login = mapped_column(String(255), nullable=True)
    provider_avatar_url = mapped_column(String(2048), nullable=True)

    oauth_client_info_encrypted = mapped_column(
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
        Index(
            "uq_integration_connections_pending_github_user",
            "user_id",
            unique=True,
            postgresql_where=text("provider = 'github' AND status = 'pending'"),
        ),
    )


class IntegrationOAuthState(Base):
    __tablename__ = "integration_oauth_states"

    id = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    integration_id = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("integration_connections.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    authorization_url = mapped_column(Text, nullable=True)

    authorization_code_encrypted = mapped_column(
        Text,
        nullable=True,
    )

    callback_iss = mapped_column(
        String(2048),
        nullable=True,
    )

    callback_error = mapped_column(
        String(255),
        nullable=True,
    )

    callback_received_at = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    state_hash = mapped_column(String(64), nullable=True, unique=True, index=True)
    provider = mapped_column(String(50), nullable=False)
    user_id = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    code_verifier_encrypted = mapped_column(String, nullable=True)
    orchestration_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    orchestration_lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    orchestration_attempts = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    redirect_uri = mapped_column(String(2048), nullable=False)
    expires_at = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    consumed_at = mapped_column(DateTime(timezone=True), nullable=True)
    created_at = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
