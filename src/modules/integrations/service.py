from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.encryption import decrypt_credentials
from modules.integrations.models import IntegrationConnection
from modules.integrations.mcp_client import discover_tools
from modules.integrations.tool_factory import convert_mcp_tool


async def get_user_integration(
    db: AsyncSession,
    user_id: UUID,
    connection_id: UUID,
) -> dict:

    result = await db.execute(
        select(IntegrationConnection).where(
            IntegrationConnection.id == connection_id,
            IntegrationConnection.user_id == user_id,
        )
    )

    connection = result.scalar_one_or_none()

    if connection is None:
        raise ValueError("Integration not found")

    if connection.status != "connected":
        raise ValueError("Integration is not connected")

    access_token = None

    if connection.credentials_encrypted:
        access_token = decrypt_credentials(connection.credentials_encrypted)

    return {
        "id": connection.id,
        "provider": connection.provider,
        "name": connection.name,
        "server_url": connection.server_url,
        "auth_type": connection.auth_type,
        "access_token": access_token,
    }


async def discover_user_integration_tools(
    db: AsyncSession,
    user_id: UUID,
    connection_id: UUID,
):
    integration = await get_user_integration(
        db=db,
        user_id=user_id,
        connection_id=connection_id,
    )

    tools = await discover_tools(
        server_url=integration["server_url"],
        access_token=integration["access_token"],
    )

    return tools


async def build_user_integration_tools(
    db: AsyncSession,
    user_id: UUID,
):
    integrations = await get_user_integrations(
        db=db,
        user_id=user_id,
    )

    all_tools = []

    for integration in integrations:
        mcp_tools = await discover_tools(
            server_url=integration["server_url"],
            access_token=integration["access_token"],
        )

        for mcp_tool in mcp_tools:
            tool = convert_mcp_tool(
                mcp_tool=mcp_tool,
                server_url=integration["server_url"],
                access_token=integration["access_token"],
            )

            all_tools.append(tool)

    return all_tools


async def get_user_integrations(
    db: AsyncSession,
    user_id: UUID,
) -> list[dict]:

    result = await db.execute(
        select(IntegrationConnection).where(
            IntegrationConnection.user_id == user_id,
            IntegrationConnection.status == "connected",
        )
    )

    connections = result.scalars().all()

    integrations = []

    for connection in connections:
        access_token = None

        if connection.credentials_encrypted:
            access_token = decrypt_credentials(connection.credentials_encrypted)

        integrations.append(
            {
                "id": connection.id,
                "provider": connection.provider,
                "name": connection.name,
                "server_url": connection.server_url,
                "auth_type": connection.auth_type,
                "access_token": access_token,
            }
        )

    return integrations
