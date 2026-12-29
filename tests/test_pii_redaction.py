import logging

from modules.privacy.schemas import PolicyContext
from modules.privacy.service import (
    PIILogRedactionFilter,
    privacy_service,
)


def test_redacts_multiple_entities_and_preserves_context():
    text = (
        "Please email john.doe@example.com or call +91 98765 43210. "
        "Aadhaar 2345 6789 0123 and PAN ABCPD1234E."
    )
    context = PolicyContext(source="test", destination="external_llm")
    result = privacy_service.protect_text(text, context=context, log=False)
    assert result.redacted
    assert "john.doe@example.com" not in result.text
    assert "98765 43210" not in result.text
    assert "2345 6789 0123" not in result.text
    assert "ABCPD1234E" not in result.text
    assert "Please email" in result.text
    assert "[REDACTED_EMAIL_ADDRESS]" in result.text


def test_overlapping_spans_are_merged_and_fully_redacted():
    text = "Contact: john.doe@example.com"
    context = PolicyContext(source="test", destination="external_llm")
    result = privacy_service.protect_text(text, context=context, log=False)
    assert "john.doe@example.com" not in result.text
    assert result.detections
    assert "Contact:" in result.text or "REDACTED" in result.text


def test_nested_dict_list_and_json_string_redaction():
    value = {
        "email": "john@example.com",
        "profile": [
            {"pan": "ABCPD1234E", "note": "call 9876543210"},
        ],
        "count": 2,
    }
    context = PolicyContext(
        source="test",
        destination="mcp_tool",
        operation="mcp_tool_write",
    )
    result = privacy_service.protect_value(value, context=context, log=False)
    assert result.redacted
    assert result.blocked
    assert "john@example.com" not in repr(result.value)
    assert "ABCPD1234E" not in repr(result.value)
    assert "9876543210" not in repr(result.value)
    assert result.value["count"] == 2

    json_text = '{"email":"john@example.com","nested":{"pan":"ABCPD1234E"}}'
    json_result = privacy_service.protect_text(
        json_text,
        context=PolicyContext(source="test", destination="external_llm"),
        log=False,
    )
    assert "john@example.com" not in json_result.text
    assert "ABCPD1234E" not in json_result.text
    assert json_result.text.startswith("{")


def test_malformed_unicode_and_json_are_safe():
    context = PolicyContext(source="test", destination="external_llm")
    malformed = '{"email": "john@example.com" \ud800'
    result = privacy_service.protect_text(malformed, context=context, log=False)
    assert "john@example.com" not in result.text
    result_unicode = privacy_service.protect_text(
        "mail john@example.com \ud800",
        context=context,
        log=False,
    )
    assert "john@example.com" not in result_unicode.text


def test_reversible_placeholders_are_scoped_and_restorable():
    text = "Email john@example.com about Aadhaar 2345 6789 0123"
    mapping: dict[str, str] = {}
    context = PolicyContext(source="test", destination="external_llm")
    result = privacy_service.protect_text(
        text,
        context=context,
        placeholders=True,
        mapping=mapping,
        log=False,
    )
    assert "john@example.com" not in result.text
    assert "2345 6789 0123" not in result.text
    assert mapping
    restored = privacy_service.restore_value(result.text, mapping)
    assert restored == text
    # A new scope gets a clean mapping.
    mapping_2: dict[str, str] = {}
    second = privacy_service.protect_text(
        text,
        context=context,
        placeholders=True,
        mapping=mapping_2,
        log=False,
    )
    assert second.text == result.text
    assert mapping_2 == mapping


def test_detector_failure_fails_closed_without_raw_leak(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("detector unavailable")

    monkeypatch.setattr(privacy_service.detector, "detect", fail)
    result = privacy_service.protect_text(
        "secret email john@example.com",
        context=PolicyContext(source="test", destination="external_llm"),
        log=False,
        fail_closed=True,
    )
    assert result.blocked
    assert "john@example.com" not in result.text
    assert "PRIVACY_SCAN_UNAVAILABLE" in result.text


def test_log_redaction_sanitizes_message_args_and_extra():
    raw = "john@example.com 2345 6789 0123"
    assert "john@example.com" not in privacy_service.redact_for_log(raw)
    payload = {"email": "john@example.com", "nested": ["9876543210"]}
    sanitized = privacy_service.sanitize_log_payload(payload)
    assert "john@example.com" not in repr(sanitized)
    assert "9876543210" not in repr(sanitized)

    filter_ = PIILogRedactionFilter()
    record = logging.LogRecord(
        "test",
        logging.INFO,
        __file__,
        1,
        "contact %s",
        ("john@example.com",),
        None,
    )
    record.customer_email = "john@example.com"
    assert filter_.filter(record) is True
    assert "john@example.com" not in record.getMessage()
    assert "john@example.com" not in repr(record.customer_email)
