from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from modules.conversations import router


@pytest.mark.asyncio
async def test_conversation_history_get_does_not_initialize_github_mcp(
    monkeypatch,
):
    user_id = uuid4()
    conversation_id = uuid4()
    db = SimpleNamespace()
    current_user = SimpleNamespace(id=user_id)

    monkeypatch.setattr(
        router,
        "get_conversation",
        AsyncMock(return_value=SimpleNamespace(id=conversation_id)),
    )
    monkeypatch.setattr(
        router,
        "get_conversation_messages",
        AsyncMock(return_value=[]),
    )
    discover_github_tools = AsyncMock()
    monkeypatch.setattr(
        "modules.integrations.mcp_client.discover_github_tools",
        discover_github_tools,
    )

    result = await router.get_messages(
        conversation_id=conversation_id,
        db=db,
        current_user=current_user,
    )

    assert result.total == 0
    assert result.messages == []
    discover_github_tools.assert_not_awaited()
