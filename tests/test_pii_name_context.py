import logging
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    Runtime,
)
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.store.memory import InMemoryStore

from modules.chat.services import process_chat, stream_chat
from modules.memory.service import UserMemoryService
from modules.privacy.conversation import (
    extract_trusted_names_from_messages,
    extract_trusted_names_from_text,
)
from modules.privacy.detector import pii_detector
from modules.privacy.middleware import PIIModelGuardMiddleware
from modules.privacy.schemas import PolicyContext
from modules.privacy.service import (
    PIILogRedactionFilter,
    privacy_service,
)
from modules.privacy.streaming import StreamingPIIRedactor


def make_request(messages):
    return ModelRequest(
        model=FakeListChatModel(responses=["ok"]),
        messages=list(messages),
        system_message=SystemMessage(content="system"),
        tools=[],
        state={"messages": list(messages)},
        runtime=Runtime(store=InMemoryStore()),
    )


def test_self_introduction_is_detected_but_trusted_only_in_conversation():
    text = "Hey, my name is Priyansh."
    detections = pii_detector.detect(text)
    person = next(item for item in detections if item.entity_type == "PERSON")
    assert text[person.start:person.end] == "Priyansh"
    assert extract_trusted_names_from_text(text) == frozenset({"Priyansh"})

    untrusted = privacy_service.protect_assistant_response(text)
    assert "Priyansh" not in untrusted.text
    assert "[REDACTED_PERSON]" in untrusted.text

    trusted = privacy_service.protect_assistant_response(
        text,
        trusted_names=frozenset({"Priyansh"}),
    )
    assert trusted.text == text


@pytest.mark.asyncio
async def test_self_introduced_name_reaches_model_and_response_is_preserved():
    captured = {}
    middleware = PIIModelGuardMiddleware(privacy_service)

    async def handler(request):
        captured["messages"] = [message.content for message in request.messages]
        return ModelResponse(
            result=[
                AIMessage(
                    content=(
                        "Nice to meet you, Priyansh! My name is Priyansh "
                        "and PAN ABCPD1234E is sensitive."
                    )
                )
            ]
        )

    response = await middleware.awrap_model_call(
        make_request([HumanMessage(content="Hey, my name is Priyansh.")]),
        handler,
    )

    assert captured["messages"] == ["Hey, my name is Priyansh."]
    assert "[PERSON_1]" not in captured["messages"][0]
    text = response.result[0].content
    assert "Nice to meet you, Priyansh!" in text
    assert "My name is Priyansh" in text
    assert "ABCPD1234E" not in text
    assert "[REDACTED_PAN_NUMBER]" in text


@pytest.mark.asyncio
async def test_recalling_name_in_same_conversation_preserves_context():
    captured = {}
    middleware = PIIModelGuardMiddleware(privacy_service)
    history = [
        HumanMessage(content="Hey, my name is Priyansh."),
        AIMessage(content="Nice to meet you, Priyansh!"),
        HumanMessage(content="What is my name?"),
    ]

    async def handler(request):
        captured["messages"] = [message.content for message in request.messages]
        return ModelResponse(
            result=[AIMessage(content="Your name is Priyansh. My name is Priyansh.")]
        )

    response = await middleware.awrap_model_call(make_request(history), handler)

    assert captured["messages"][0] == "Hey, my name is Priyansh."
    assert captured["messages"][2] == "What is my name?"
    assert response.result[0].content == "Your name is Priyansh. My name is Priyansh."


@pytest.mark.asyncio
async def test_third_party_names_in_ordinary_conversation_are_not_redacted():
    for text in (
        "My friend Rahul is joining us.",
        "Rahul will bring the synthetic demo notes.",
    ):
        assert not any(
            item.entity_type == "PERSON"
            for item in pii_detector.detect(text)
        )
        assert privacy_service.protect_assistant_response(text).text == text

    captured = {}
    middleware = PIIModelGuardMiddleware(privacy_service)

    async def handler(request):
        captured["content"] = request.messages[0].content
        return ModelResponse(result=[AIMessage(content="That's great!")])

    response = await middleware.awrap_model_call(
        make_request([HumanMessage(content="My friend Rahul is joining us.")]),
        handler,
    )
    assert captured["content"] == "My friend Rahul is joining us."
    assert response.result[0].content == "That's great!"


def test_names_in_sensitive_document_remain_redacted_even_with_trusted_name():
    text = (
        "Document: employee name: Rahul Sharma, my name is Priyansh, "
        "PAN ABCPD1234E, Aadhaar 2345 6789 0123."
    )
    result = privacy_service.protect_text(
        text,
        context=PolicyContext(
            source="document",
            destination="external_llm",
            trusted_names=frozenset({"Priyansh", "Rahul Sharma"}),
        ),
    )
    assert "Rahul Sharma" not in result.text
    assert "Priyansh" not in result.text
    assert "ABCPD1234E" not in result.text
    assert "2345 6789 0123" not in result.text
    assert "[REDACTED_PERSON]" in result.text
    assert "[REDACTED_PAN_NUMBER]" in result.text


def test_name_is_redacted_in_application_logs_and_telemetry_payloads():
    raw = "User said my name is Priyansh and Aadhaar 2345 6789 0123"
    redacted = privacy_service.redact_for_log(raw)
    assert "Priyansh" not in redacted
    assert "2345 6789 0123" not in redacted
    assert "[REDACTED_PERSON]" in redacted

    filter_ = PIILogRedactionFilter()
    record = logging.LogRecord(
        "test",
        logging.INFO,
        __file__,
        1,
        "synthetic message: %s",
        (raw,),
        None,
    )
    record.customer_message = raw
    assert filter_.filter(record) is True
    assert "Priyansh" not in record.getMessage()
    assert "Priyansh" not in repr(record.customer_message)

    sanitized = privacy_service.sanitize_log_payload({"message": raw})
    assert "Priyansh" not in repr(sanitized)


def test_streaming_redactor_preserves_trusted_name_and_redacts_high_risk():
    redactor = StreamingPIIRedactor(trusted_names=frozenset({"Priyansh"}))
    chunks = [
        "Nice to meet you, Priy",
        "ansh! My name is Priy",
        "ansh, Aadhaar 2345 6789 0123, PAN ABCPD1234E, ",
        "UPI eval.user@okaxis.",
    ]
    output = "".join(redactor.feed(chunk) for chunk in chunks)
    output += redactor.flush()
    assert "Priyansh" in output
    assert "My name is Priyansh" in output
    assert "2345 6789 0123" not in output
    assert "ABCPD1234E" not in output
    assert "eval.user@okaxis" not in output
    assert "[REDACTED_AADHAAR_NUMBER]" in output
    assert "[REDACTED_PAN_NUMBER]" in output
    assert "[REDACTED_UPI_ID]" in output


@pytest.mark.asyncio
async def test_stream_chat_uses_conversation_name_context_and_redacts_other_pii():
    class FakeAgent:
        checkpointer = object()

        async def aget_state(self, config):
            return SimpleNamespace(
                values={
                    "messages": [
                        HumanMessage(content="Hey, my name is Priyansh."),
                    ]
                }
            )

        async def astream_events(self, *args, **kwargs):
            chunks = [
                "Nice to meet you, Priy",
                "ansh! My name is Priyansh and PAN ",
                "ABCPD1234E.",
            ]
            for chunk in chunks:
                yield {
                    "event": "on_chat_model_stream",
                    "name": "agentos-supervisor",
                    "run_id": "model-1",
                    "data": {"chunk": SimpleNamespace(content=chunk)},
                }

    events = [
        event
        async for event in stream_chat(
            agent=FakeAgent(),
            message="What is my name?",
            thread_id="thread-name-stream",
        )
    ]
    tokens = "".join(
        event["content"] for event in events if event["type"] == "token"
    )
    assert "Priyansh" in tokens
    assert "My name is Priyansh" in tokens
    assert "[PERSON_1]" not in tokens
    assert "[REDACTED_PERSON]" not in tokens
    assert "ABCPD1234E" not in tokens
    assert "[REDACTED_PAN_NUMBER]" in tokens


@pytest.mark.asyncio
async def test_process_chat_preserves_name_but_redacts_high_risk_pii():
    class FakeAgent:
        async def ainvoke(self, *args, **kwargs):
            return {
                "messages": [
                    HumanMessage(content="My name is Priyansh."),
                    AIMessage(
                        content=(
                            "Nice to meet you, Priyansh! My name is Priyansh, "
                            "PAN ABCPD1234E, UPI eval.user@okaxis."
                        )
                    ),
                ]
            }

    response = await process_chat(
        FakeAgent(),
        "My name is Priyansh.",
        "thread-name-nonstream",
    )
    assert "Priyansh" in response
    assert "My name is Priyansh" in response
    assert "ABCPD1234E" not in response
    assert "eval.user@okaxis" not in response
    assert "[REDACTED_PAN_NUMBER]" in response
    assert "[REDACTED_UPI_ID]" in response


@pytest.mark.asyncio
async def test_cross_user_context_cannot_expose_another_users_name():
    middleware = PIIModelGuardMiddleware(privacy_service)
    captured = {}

    async def handler(request):
        captured["content"] = request.messages[0].content
        return ModelResponse(
            result=[AIMessage(content="My name is Priyansh.")]
        )

    # User B has no self-introduction in their conversation.
    response = await middleware.awrap_model_call(
        make_request([HumanMessage(content="What is my name?")]),
        handler,
    )
    assert captured["content"] == "What is my name?"
    assert "Priyansh" not in response.result[0].content
    assert "[REDACTED_PERSON]" in response.result[0].content

    assert extract_trusted_names_from_messages(
        [HumanMessage(content="My friend Priyansh is visiting.")]
    ) == frozenset()


@pytest.mark.asyncio
async def test_self_introduced_name_is_not_automatically_persisted_to_memory():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()
    stored = await service.extract_and_store(
        user_id,
        thread_id="thread-name-memory",
        user_message="Hey, my name is Priyansh.",
    )
    assert stored == []
    assert await service.retrieve(user_id, "Priyansh") == []

    # Existing explicit-consent memory behavior remains unchanged.
    explicit = await service.extract_and_store(
        user_id,
        thread_id="thread-name-memory",
        user_message="Remember that my name is Priyansh.",
    )
    assert explicit
    assert explicit[0].category == "profile"


def test_aadhaar_pan_upi_redaction_remains_intact_with_trusted_name():
    text = (
        "Priyansh shared Aadhaar 2345 6789 0123, PAN ABCPD1234E, "
        "UPI eval.user@okaxis."
    )
    result = privacy_service.protect_assistant_response(
        text,
        trusted_names=frozenset({"Priyansh"}),
    )
    # Bare names are not over-redacted; high-risk identifiers remain masked.
    assert "Priyansh" in result.text
    assert "2345 6789 0123" not in result.text
    assert "ABCPD1234E" not in result.text
    assert "eval.user@okaxis" not in result.text
    assert "[REDACTED_AADHAAR_NUMBER]" in result.text
    assert "[REDACTED_PAN_NUMBER]" in result.text
    assert "[REDACTED_UPI_ID]" in result.text
