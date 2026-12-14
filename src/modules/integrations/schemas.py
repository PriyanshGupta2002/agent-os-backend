from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class IntegrationCreate(BaseModel):
    provider: str
    name: str
    server_url: str
    auth_type: Literal["none", "bearer"] = "none"
    access_token: str | None = None


class IntegrationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    provider: str
    name: str
    server_url: str
    auth_type: str
    status: str
    last_connected_at: datetime | None
    provider_account_login: str | None = None
    provider_avatar_url: str | None = None
    created_at: datetime
    updated_at: datetime


class McpOAuthAttemptResponse(BaseModel):
    attempt_id: UUID
    authorization_url: str | None = None
    callback_received: bool
    expires_at: datetime
    status: Literal["pending", "connected", "failed", "expired"]
    error: str | None = None
