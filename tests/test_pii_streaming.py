import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

import modules.chat.services as chat_services
from modules.chat.services import stream_chat
from modules.privacy.service import privacy_service
from modules.privacy.streaming import StreamingPIIError, StreamingPIIRedactor


class FakeAgent:
    def __init__(self, events, *, error_after=None, wait_event=None):
        self.events = events
        self.error_after = error_after
        self.wait_event = wait_event

    async def astream_events(self, *args, **kwargs):
        for index, event in enumerate(self.events):
            if index == self.error_after:
                raise RuntimeError("synthetic model failure")
            yield event
            if self.wait_event is not None:
                await self.wait_event.wait()
        if self.error_after == len(self.events):
            raise RuntimeError("synthetic model failure")


def token_chunk(content):
    return {
        "event": "on_chat_model_stream",
        "name": "agentos-supervisor",
        "run_id": "model-stream",
        "data": {"chunk": SimpleNamespace(content=content)},
    }


def run_redactor_chunks(chunks, *, flush=True, max_buffer_chars=None):
    kwargs = {}
    if max_buffer_chars is not None:
        kwargs["max_buffer_chars"] = max_buffer_chars
    redactor = StreamingPIIRedactor(**kwargs)
    emitted_parts = []
    for chunk in chunks:
        emitted_parts.append(redactor.feed(chunk))
    if flush:
        emitted_parts.append(redactor.flush())
    return "".join(emitted_parts), redactor


IDENTIFIER_CASES = (
    (
        "aadhaar",
        "Synthetic note: Aadhaar 2345 6789 0123 complete.",
        "2345 6789 0123",
        "[REDACTED_AADHAAR_NUMBER]",
    ),
    (
        "pan",
        "Synthetic note: PAN ABCPD1234E complete.",
        "ABCPD1234E",
        "[REDACTED_PAN_NUMBER]",
    ),
    (
        "upi",
        "Synthetic note: pay UPI eval.user@okaxis complete.",
        "eval.user@okaxis",
        "[REDACTED_UPI_ID]",
    ),
    (
        "phone",
        "Synthetic note: Call +91 98765 43210 complete.",
        "+91 98765 43210",
        "[REDACTED_PHONE_NUMBER]",
    ),
    (
        "email",
        "Synthetic note: email eval.user@example.test complete.",
        "eval.user@example.test",
        "[REDACTED_EMAIL_ADDRESS]",
    ),
)


@pytest.mark.parametrize(
    ("name", "text", "forbidden", "label"),
    IDENTIFIER_CASES,
    ids=[case[0] for case in IDENTIFIER_CASES],
)
def test_identifier_is_redacted_for_every_two_chunk_boundary(
    name,
    text,
    forbidden,
    label,
):
    for split_at in range(1, len(text)):
        redactor = StreamingPIIRedactor()
        pieces = []
        for chunk in (text[:split_at], text[split_at:]):
            pieces.append(redactor.feed(chunk))
            assert forbidden not in "".join(pieces), (
                f"{name} leaked at split {split_at}"
            )
        pieces.append(redactor.flush())
        emitted = "".join(pieces)
        assert forbidden not in emitted
        assert label in emitted
        assert redactor.buffer_size == 0
        assert redactor.context_size == 0


@pytest.mark.parametrize(
    ("name", "text", "forbidden", "label"),
    IDENTIFIER_CASES,
    ids=[case[0] for case in IDENTIFIER_CASES],
)
def test_identifier_is_redacted_for_one_character_chunks(
    name,
    text,
    forbidden,
    label,
):
    redactor = StreamingPIIRedactor()
    emitted_parts = []
    for char in text:
        emitted_parts.append(redactor.feed(char))
        assert forbidden not in "".join(emitted_parts)
    emitted_parts.append(redactor.flush())
    emitted = "".join(emitted_parts)
    assert forbidden not in emitted
    assert label in emitted
    assert redactor.buffer_size == 0
    assert redactor.context_size == 0


def test_identifier_split_at_multiple_boundaries_in_one_stream():
    chunks = [
        "Note: Aadhaar 234",
        "5 6789 01",
        "23 and PAN ABCP",
        "D1234E; email eval.user@exa",
        "mple.test; UPI eval.",
        "user@okax",
        "is; phone +91 987",
        "65 43210.",
    ]
    redactor = StreamingPIIRedactor()
    emitted = []
    for chunk in chunks:
        emitted.append(redactor.feed(chunk))
        cumulative = "".join(emitted)
        for forbidden in (
            "2345 6789 0123",
            "ABCPD1234E",
            "eval.user@example.test",
            "eval.user@okaxis",
            "+91 98765 43210",
        ):
            assert forbidden not in cumulative
    emitted.append(redactor.flush())
    output = "".join(emitted)
    assert "2345 6789 0123" not in output
    assert "ABCPD1234E" not in output
    assert "eval.user@example.test" not in output
    assert "eval.user@okaxis" not in output
    assert "+91 98765 43210" not in output
    assert "[REDACTED_AADHAAR_NUMBER]" in output
    assert "[REDACTED_PAN_NUMBER]" in output
    assert "[REDACTED_EMAIL_ADDRESS]" in output
    assert "[REDACTED_UPI_ID]" in output
    assert "[REDACTED_PHONE_NUMBER]" in output


def test_false_positives_across_unrelated_adjacent_chunks_are_preserved():
    chunks = [
        "The version is 1.",
        "2.3 and the mock order is 123456",
        "789012.",
        " Email-like text without a domain stays safe.",
    ]
    redactor = StreamingPIIRedactor()
    emitted = "".join(redactor.feed(chunk) for chunk in chunks)
    emitted += redactor.flush()
    assert emitted == "".join(chunks)
    assert "[REDACTED" not in emitted


def test_punctuation_and_whitespace_boundaries_are_preserved():
    text = "Aadhaar 2345 6789 0123, PAN ABCPD1234E."
    redactor = StreamingPIIRedactor()
    chunks = ["Aadhaar 2345 6789 ", "0123, PAN ABCP", "D1234E."]
    output = "".join(redactor.feed(chunk) for chunk in chunks) + redactor.flush()
    assert "2345 6789 0123" not in output
    assert "ABCPD1234E" not in output
    assert "[REDACTED_AADHAAR_NUMBER], " in output
    assert "[REDACTED_PAN_NUMBER]." in output


def test_final_flush_releases_held_identifier_and_clears_buffer():
    redactor = StreamingPIIRedactor()
    first = redactor.feed("Aadhaar 2345 6789 0123")
    assert "2345 6789 0123" not in first
    assert redactor.buffer_size > 0
    flushed = redactor.flush()
    assert "2345 6789 0123" not in (first + flushed)
    assert "[REDACTED_AADHAAR_NUMBER]" in (first + flushed)
    assert redactor.buffer_size == 0
    assert redactor.context_size == 0
    assert redactor.flush() == ""


def test_final_flush_fails_closed_on_incomplete_identifier_candidates():
    incomplete_cases = (
        ("Email eval.user@example", "eval.user@example", "[REDACTED_IDENTIFIER]"),
        ("Aadhaar 2345 67", "2345 67", "[REDACTED_SENSITIVE_IDENTIFIER]"),
        ("PAN ABCPD12", "ABCPD12", "[REDACTED_PAN_NUMBER]"),
        ("token ghp_abcdefghij", "ghp_abcdefghij", "[REDACTED_AUTH_SECRET]"),
    )
    for text, forbidden, label in incomplete_cases:
        redactor = StreamingPIIRedactor()
        emitted = redactor.feed(text) + redactor.flush()
        assert forbidden not in emitted
        assert label in emitted
        assert redactor.buffer_size == 0


def test_close_clears_buffered_sensitive_text_without_emitting():
    redactor = StreamingPIIRedactor()
    emitted = redactor.feed("Email eval.user@exa")
    assert "eval.user@exa" not in emitted
    assert redactor.buffer_size > 0
    redactor.close()
    assert redactor.buffer_size == 0
    assert redactor.context_size == 0
    assert redactor.flush() == ""
    with pytest.raises(StreamingPIIError):
        redactor.feed("more")


def test_detector_error_fails_closed_and_clears_buffer(monkeypatch):
    redactor = StreamingPIIRedactor()

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic detector failure")

    monkeypatch.setattr(privacy_service.detector, "detect", fail)
    with pytest.raises(StreamingPIIError):
        redactor.feed("Email eval.user@example.test")
    assert redactor.buffer_size == 0
    assert redactor.context_size == 0


def test_buffer_limit_clears_and_fails_closed():
    redactor = StreamingPIIRedactor(max_buffer_chars=16)
    with pytest.raises(StreamingPIIError):
        redactor.feed("x" * 100)
    assert redactor.buffer_size == 0
    assert redactor.context_size == 0


@pytest.mark.asyncio
async def test_stream_chat_redacts_split_pii_in_emitted_sse_payloads(caplog):
    text = (
        "Email eval.user@example.test, Aadhaar 2345 6789 0123, "
        "PAN ABCPD1234E and UPI eval.user@okaxis."
    )
    chunks = [
        text[index : index + 5] for index in range(0, len(text), 5)
    ]
    agent = FakeAgent([token_chunk(chunk) for chunk in chunks])
    with caplog.at_level(logging.DEBUG):
        events = [
            event
            async for event in stream_chat(
                agent=agent,
                message="Show synthetic details.",
                thread_id="thread-pii-stream",
            )
        ]
    payloads = json.dumps(events, default=str)
    tokens = "".join(
        event["content"] for event in events if event["type"] == "token"
    )
    for forbidden in (
        "eval.user@example.test",
        "2345 6789 0123",
        "ABCPD1234E",
        "eval.user@okaxis",
    ):
        assert forbidden not in tokens
        assert forbidden not in payloads
        assert forbidden not in caplog.text
    assert "[REDACTED_EMAIL_ADDRESS]" in tokens
    assert "[REDACTED_AADHAAR_NUMBER]" in tokens
    assert "[REDACTED_PAN_NUMBER]" in tokens
    assert "[REDACTED_UPI_ID]" in tokens
    assert events[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_stream_chat_exception_clears_pending_sensitive_buffer(monkeypatch):
    instances = []

    class TrackingRedactor(StreamingPIIRedactor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)

    monkeypatch.setattr(chat_services, "StreamingPIIRedactor", TrackingRedactor)
    agent = FakeAgent(
        [token_chunk("Email eval.user@exa")],
        error_after=1,
    )
    events = []
    with pytest.raises(RuntimeError):
        async for event in stream_chat(
            agent=agent,
            message="Show synthetic email.",
            thread_id="thread-pii-error",
        ):
            events.append(event)
    assert "eval.user@exa" not in repr(events)
    assert instances and instances[0].buffer_size == 0
    assert instances[0].context_size == 0


@pytest.mark.asyncio
async def test_stream_chat_cancellation_clears_pending_sensitive_buffer(monkeypatch):
    instances = []

    class TrackingRedactor(StreamingPIIRedactor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)

    monkeypatch.setattr(chat_services, "StreamingPIIRedactor", TrackingRedactor)
    release = asyncio.Event()
    agent = FakeAgent(
        [token_chunk("Hello eval.user@exa")],
        wait_event=release,
    )
    generator = stream_chat(
        agent=agent,
        message="Show synthetic email.",
        thread_id="thread-pii-cancel",
    )
    events = []
    try:
        while True:
            event = await generator.__anext__()
            events.append(event)
            if event["type"] == "token":
                break
        assert "eval.user@exa" not in repr(events)
        assert instances and instances[0].buffer_size > 0
    finally:
        release.set()
        await generator.aclose()
    assert instances and instances[0].buffer_size == 0
    assert instances[0].context_size == 0


@pytest.mark.asyncio
async def test_stream_chat_detector_failure_emits_no_sensitive_content(
    monkeypatch,
):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic detector outage")

    monkeypatch.setattr(privacy_service.detector, "detect", fail)
    agent = FakeAgent([token_chunk("Email eval.user@example.test")])
    events = []
    with pytest.raises(StreamingPIIError):
        async for event in stream_chat(
            agent=agent,
            message="Show synthetic email.",
            thread_id="thread-pii-failure",
        ):
            events.append(event)
    assert "eval.user@example.test" not in repr(events)
    assert not any(event.get("type") == "token" for event in events)


def test_recognizer_failure_during_streaming_fails_closed(monkeypatch):
    import modules.privacy.detector as detector_module

    def fail(text, *, strict=False):
        if strict:
            raise RuntimeError("synthetic recognizer failure")
        return []

    monkeypatch.setattr(detector_module, "recognize_candidates", fail)
    redactor = StreamingPIIRedactor()
    with pytest.raises(StreamingPIIError):
        redactor.feed("Uncached synthetic text 991122334455")
    assert redactor.buffer_size == 0
    assert redactor.context_size == 0
