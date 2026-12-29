import logging
from uuid import uuid4

import pytest
from langgraph.store.memory import InMemoryStore

from core.config import settings
from modules.memory.service import UserMemoryService


async def seed_raw_memory(store, user_id, content, monkeypatch):
    monkeypatch.setattr(settings, "pii_memory_protection", False)
    service = UserMemoryService(store)
    record = await service.remember(
        user_id,
        content=content,
        category="preference",
        explicit=True,
    )
    monkeypatch.setattr(settings, "pii_memory_protection", True)
    assert record is not None
    return record


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "I prefer Python; my Aadhaar is 2345 6789 0123.",
        "Remember that my PAN is ABCPD1234E.",
        "Remember my credit card 4111 1111 1111 1111.",
        "Remember my email is john@example.com.",
        "Remember my phone number is +91 98765 43210.",
        "Remember my home address is 123 Main Street, Mumbai.",
        "Remember that my password is hunter2.",
        "Remember my API key is sk-abcdefghijklmnopqrstuvwxyz1234.",
        "Remember my bank account number is 123456789012 and IFSC HDFC0001234.",
    ],
)
async def test_memory_extraction_rejects_high_risk_pii(message, caplog):
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()
    with caplog.at_level(logging.INFO):
        stored = await service.extract_and_store(
            user_id,
            thread_id="thread-1",
            user_message=message,
        )
    assert stored == []
    assert await service.retrieve(user_id, "my") == []
    # Logs may contain sanitized metadata, never the raw PII value.
    for raw in (
        "2345 6789 0123",
        "ABCPD1234E",
        "4111 1111 1111 1111",
        "john@example.com",
        "98765 43210",
        "123 Main Street",
        "hunter2",
        "sk-abcdefghijklmnopqrstuvwxyz1234",
        "123456789012",
        "HDFC0001234",
    ):
        assert raw not in caplog.text


@pytest.mark.asyncio
async def test_direct_remember_rejects_pii_and_never_reports_success():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()

    assert (
        await service.remember(
            user_id,
            content="My Aadhaar is 2345 6789 0123",
            category="profile",
            explicit=True,
        )
        is None
    )
    assert (
        await service.remember(
            user_id,
            content="Contact me at john@example.com",
            category="preference",
            explicit=True,
        )
        is None
    )
    assert await service.retrieve(user_id, "Aadhaar email") == []

    # Ordinary non-PII memories remain allowed.
    saved = await service.remember(
        user_id,
        content="I prefer concise technical explanations.",
        category="preference",
        explicit=True,
    )
    assert saved is not None
    assert len(await service.retrieve(user_id, "explanations")) == 1


@pytest.mark.asyncio
async def test_legacy_stored_pii_is_filtered_before_prompt_injection(
    monkeypatch,
):
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()
    await seed_raw_memory(
        store,
        user_id,
        "My email is john@example.com and Aadhaar 2345 6789 0123",
        monkeypatch,
    )

    retrieved = await service.retrieve(user_id, "email Aadhaar")
    assert len(retrieved) == 1
    assert "john@example.com" not in retrieved[0].content
    assert "2345 6789 0123" not in retrieved[0].content

    prompt_context = await service.build_prompt_context(user_id, "email Aadhaar")
    assert "john@example.com" not in prompt_context
    assert "2345 6789 0123" not in prompt_context
    assert "REDACTED" in prompt_context


@pytest.mark.asyncio
async def test_memory_pii_isolation_and_scoped_deletion(monkeypatch):
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_a = uuid4()
    user_b = uuid4()
    await seed_raw_memory(
        store,
        user_a,
        "User A private email alice@example.com",
        monkeypatch,
    )
    await seed_raw_memory(
        store,
        user_b,
        "User B preference for Rust",
        monkeypatch,
    )

    context_a = await service.build_prompt_context(user_a, "email private")
    context_b = await service.build_prompt_context(user_b, "Rust preference")
    assert "alice@example.com" not in context_a
    assert "Rust" not in context_a
    assert "alice@example.com" not in context_b
    assert "User B" in context_b or "Rust" in context_b

    deleted = await service.forget(user_a, query="private email")
    assert deleted >= 1
    assert "alice@example.com" not in await service.build_prompt_context(
        user_a, "private email"
    )
    assert "Rust" in await service.build_prompt_context(user_b, "Rust")
