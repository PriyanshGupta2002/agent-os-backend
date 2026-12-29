from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langgraph.store.memory import InMemoryStore

from db.session import AsyncSessionLocal
from modules.agent_protocol.services import AgentProtocolService
from modules.authentication.models import User
from modules.conversations.models import Conversation
from modules.memory.service import UserMemoryService, ensure_store_schema
from modules.runs.manager import RunManager


class FakeEventBroker:
    def __init__(self):
        self.events = []

    async def publish(self, thread_id, event, run_id):
        self.events.append(event)
        return event


@pytest.mark.asyncio
async def test_memory_namespace_isolation_and_scoped_forget():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_a = uuid4()
    user_b = uuid4()

    await service.extract_and_store(
        user_a,
        thread_id="thread-a",
        user_message="I prefer Python for data work.",
    )
    await service.extract_and_store(
        user_b,
        thread_id="thread-b",
        user_message="I prefer Python for web work.",
    )

    context_a = await service.build_prompt_context(user_a, "Python")
    context_b = await service.build_prompt_context(user_b, "Python")
    assert "data work" in context_a
    assert "web work" not in context_a
    assert "web work" in context_b
    assert "data work" not in context_b

    deleted = await service.forget(user_a, query="I prefer Python")
    assert deleted == 1
    assert await service.build_prompt_context(user_a, "Python") == ""
    assert "web work" in await service.build_prompt_context(user_b, "Python")


@pytest.mark.asyncio
async def test_memory_extracts_explicit_and_implicit_stable_facts():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()

    records = await service.extract_and_store(
        user_id,
        thread_id="t1",
        user_message="I prefer concise technical explanations.",
    )
    assert [record.category for record in records] == ["preference"]

    records = await service.extract_and_store(
        user_id,
        thread_id="t2",
        user_message="I am currently building an AI agent platform.",
    )
    assert [record.category for record in records] == ["project"]

    records = await service.extract_and_store(
        user_id,
        thread_id="t3",
        user_message="Remember that my name is Priyansh.",
    )
    assert [record.category for record in records] == ["profile"]
    assert "Priyansh" in records[0].content

    records = await service.extract_and_store(
        user_id,
        thread_id="t4",
        user_message="Always answer in bullet points.",
    )
    assert [record.category for record in records] == ["instruction"]

    records = await service.extract_and_store(
        user_id,
        thread_id="t5",
        user_message="My workflow is tests first, then implementation.",
    )
    assert [record.category for record in records] == ["workflow"]
    assert records[0].source_thread_id == "t5"


@pytest.mark.asyncio
async def test_memory_deduplicates_and_updates_on_correction():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()

    first = await service.extract_and_store(
        user_id,
        thread_id="t1",
        user_message="I prefer Python over JavaScript.",
    )
    duplicate = await service.extract_and_store(
        user_id,
        thread_id="t2",
        user_message="I prefer Python over JavaScript.",
    )
    assert len(duplicate) == 1
    assert duplicate[0].memory_id == first[0].memory_id
    assert len(await service.retrieve(user_id, "Python")) == 1

    corrected = await service.extract_and_store(
        user_id,
        thread_id="t3",
        user_message="Actually, I prefer JavaScript over Python.",
    )
    assert len(corrected) == 1
    assert corrected[0].memory_id == first[0].memory_id
    assert "JavaScript" in corrected[0].content
    assert "data" not in corrected[0].content


@pytest.mark.asyncio
async def test_memory_forget_command_and_sensitive_data_guard():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()

    await service.extract_and_store(
        user_id,
        thread_id="t1",
        user_message="I prefer Python over JavaScript.",
    )
    await service.extract_and_store(
        user_id,
        thread_id="t2",
        user_message="Forget that I prefer Python.",
    )
    assert await service.retrieve(user_id, "Python") == []

    secret_records = await service.extract_and_store(
        user_id,
        thread_id="t3",
        user_message="Remember that my password is hunter2 and my API key is sk-abcdefghijklmnopqrstuvwxyz1234.",
    )
    assert secret_records == []
    assert await service.retrieve(user_id, "password") == []
    assert await service.retrieve(user_id, "API key") == []

    # Tool output / assistant claims are not treated as user facts.
    ignored = await service.extract_and_store(
        user_id,
        thread_id="t4",
        user_message="What is the weather?",
        assistant_message="I prefer Python over JavaScript.",
    )
    assert ignored == []


@pytest.mark.asyncio
async def test_memory_temporary_expiry_and_relevance_budget():
    store = InMemoryStore()
    service = UserMemoryService(
        store,
        max_items=2,
        token_budget=80,
        search_limit=50,
    )
    user_id = uuid4()

    temp = await service.extract_and_store(
        user_id,
        thread_id="t1",
        user_message="I prefer dark mode for now.",
    )
    assert temp and temp[0].expires_at is not None

    await service.remember(
        user_id,
        content="I prefer Python for backend development.",
        category="preference",
        source_thread_id="t2",
    )
    await service.remember(
        user_id,
        content="My project uses FastAPI and PostgreSQL.",
        category="project",
        source_thread_id="t2",
    )
    await service.remember(
        user_id,
        content="I prefer Rust for systems programming.",
        category="preference",
        source_thread_id="t2",
    )

    python_results = await service.retrieve(user_id, "Python backend")
    assert python_results
    assert all(
        "Python" in record.content or "backend" in record.content
        for record in python_results
    )
    assert all("Rust" not in record.content for record in python_results)

    capped = await service.retrieve(user_id, "Python project FastAPI")
    assert len(capped) <= 2

    context = await service.build_prompt_context(user_id, "Python")
    assert context.startswith("<user_memory>")
    assert context.endswith("</user_memory>")
    assert "background context only" in context


@pytest.mark.asyncio
async def test_ensure_store_schema_runs_setup_only_when_missing():
    class UninitializedStore:
        def __init__(self):
            self.setup_calls = 0

        async def alist_namespaces(self, limit=1):
            if self.setup_calls == 0:
                raise RuntimeError("relation store does not exist")
            return []

        async def setup(self):
            self.setup_calls += 1

    store = UninitializedStore()
    assert await ensure_store_schema(store) is True
    assert store.setup_calls == 1

    class ReadyStore:
        def __init__(self):
            self.setup_calls = 0

        async def alist_namespaces(self, limit=1):
            return []

        async def setup(self):
            self.setup_calls += 1

    ready = ReadyStore()
    assert await ensure_store_schema(ready) is False
    assert ready.setup_calls == 0


@pytest.mark.asyncio
async def test_build_agent_injects_relevant_memory_scoped_to_authenticated_user(
    monkeypatch,
):
    store = InMemoryStore()
    memory = UserMemoryService(store)
    user_id = uuid4()
    other_user_id = uuid4()
    await memory.remember(
        user_id,
        content="I prefer Python for backend work.",
        category="preference",
    )
    await memory.remember(
        other_user_id,
        content="I prefer Python for web work.",
        category="preference",
    )

    captured = {}

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        fake_create_agent,
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        AsyncMock(return_value=[]),
    )

    service = AgentProtocolService(
        agent=None,
        run_manager=Mock(),
        event_broker=FakeEventBroker(),
        store=store,
    )
    await service._build_agent(user_id, query="What language do I use for Python?")

    assert captured["store"] is store
    assert "backend work" in captured["memory_context"]
    assert "web work" not in captured["memory_context"]
    assert "Python" in captured["memory_context"]


@pytest.mark.asyncio
async def test_execute_extracts_user_memory_after_successful_completion(
    monkeypatch,
):
    store = InMemoryStore()
    memory = UserMemoryService(store)
    user_id = uuid4()
    conversation_id = uuid4()

    class FakeAgent:
        async def aget_state(self, config):
            return SimpleNamespace(tasks=[])

    async def fake_stream_chat(agent, message, thread_id, resume=None):
        yield {"type": "token", "content": "Sure, noted."}
        yield {"type": "done"}

    monkeypatch.setattr(
        "modules.agent_protocol.services.create_agent",
        Mock(return_value=FakeAgent()),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.build_user_integration_tools",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "modules.agent_protocol.services.stream_chat",
        fake_stream_chat,
    )

    async with AsyncSessionLocal() as db:
        user = User(
            email=f"memory-{uuid4()}@example.com",
            hashed_password="test-password-hash",
        )
        db.add(user)
        await db.flush()
        conversation = Conversation(user_id=user.id, title="Memory")
        db.add(conversation)
        await db.commit()
        await db.refresh(user)
        await db.refresh(conversation)
        user_id = user.id
        conversation_id = conversation.id

    manager = RunManager()
    service = AgentProtocolService(
        agent=None,
        run_manager=manager,
        event_broker=FakeEventBroker(),
        checkpointer=object(),
        store=store,
    )
    try:
        run = await manager.create_run(conversation_id)
        await manager.start_run(run.id)
        await service._execute(
            run_id=run.id,
            thread_id=str(conversation_id),
            message="I prefer Python over JavaScript.",
            user_id=user_id,
        )
        records = await memory.retrieve(user_id, "Python")
        assert len(records) == 1
        assert "Python" in records[0].content
    finally:
        async with AsyncSessionLocal() as db:
            stored_user = await db.get(User, user_id)
            if stored_user is not None:
                await db.delete(stored_user)
                await db.commit()
