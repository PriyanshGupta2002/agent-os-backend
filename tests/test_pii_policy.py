import pytest

from core.config import settings
from modules.privacy.detector import pii_detector
from modules.privacy.policy import PIIPolicyEngine
from modules.privacy.schemas import (
    Detection,
    PolicyAction,
    PolicyContext,
    RiskLevel,
)


def detection(text, entity_type):
    matches = [
        item for item in pii_detector.detect(text) if item.entity_type == entity_type
    ]
    assert matches, f"no {entity_type} detection in {text!r}"
    return matches[0]


def action_for(text, entity_type, context):
    engine = PIIPolicyEngine()
    return engine.evaluate(detection(text, entity_type), context).action


def test_risk_levels_are_assigned_to_entity_types():
    assert detection("a@b.com", "EMAIL_ADDRESS").risk_level == "medium"
    assert detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER").risk_level == "critical"
    assert detection("PAN ABCPD1234E", "PAN_NUMBER").risk_level == "critical"
    assert detection("Address: 123 Main Street", "HOME_ADDRESS").risk_level == "high"
    assert detection("IP 192.168.1.10", "IP_ADDRESS").risk_level == "low"


def test_external_llm_redacts_pii_but_preserves_low_risk():
    email = detection("a@b.com", "EMAIL_ADDRESS")
    aadhaar = detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER")
    ip = detection("IP 192.168.1.10", "IP_ADDRESS")
    context = PolicyContext(source="llm_request", destination="external_llm")
    engine = PIIPolicyEngine()
    assert engine.evaluate(email, context).action == PolicyAction.REDACT
    assert engine.evaluate(aadhaar, context).action == PolicyAction.REDACT
    assert engine.evaluate(ip, context).action == PolicyAction.ALLOW

    # Credentials are always redacted, never sent to the model.
    secret = detection("password is hunter2", "AUTH_SECRET")
    assert engine.evaluate(secret, context).action == PolicyAction.REDACT


def test_authorized_purpose_exception_allows_bound_entity_only():
    email = detection("a@b.com", "EMAIL_ADDRESS")
    aadhaar = detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER")
    context = PolicyContext(
        source="llm_request",
        destination="external_llm",
        authorized=True,
        authorized_entities=frozenset({"EMAIL_ADDRESS"}),
    )
    engine = PIIPolicyEngine()
    assert engine.evaluate(email, context).action == PolicyAction.ALLOW
    assert engine.evaluate(aadhaar, context).action == PolicyAction.REDACT

    # Credentials cannot be opted into an authorized exception.
    secret = detection("password is hunter2", "AUTH_SECRET")
    assert engine.evaluate(secret, context).action == PolicyAction.REDACT


def test_public_search_blocks_high_risk_and_redacts_contact():
    context = PolicyContext(source="mcp_tool_args", destination="public_search")
    engine = PIIPolicyEngine()
    assert (
        engine.evaluate(
            detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER"),
            context,
        ).action
        == PolicyAction.BLOCK
    )
    assert (
        engine.evaluate(detection("a@b.com", "EMAIL_ADDRESS"), context).action
        == PolicyAction.REDACT
    )


def test_mcp_tool_blocks_high_risk_and_requires_approval_for_contact():
    context = PolicyContext(
        source="mcp_tool_args",
        destination="mcp_tool",
        provider="github",
    )
    engine = PIIPolicyEngine()
    assert (
        engine.evaluate(detection("PAN ABCPD1234E", "PAN_NUMBER"), context).action
        == PolicyAction.BLOCK
    )
    assert (
        engine.evaluate(detection("a@b.com", "EMAIL_ADDRESS"), context).action
        == PolicyAction.REQUIRE_APPROVAL
    )

    authorized_medium = PolicyContext(
        source="mcp_tool_args",
        destination="mcp_tool",
        provider="github",
        authorized=True,
        authorized_entities=frozenset({"EMAIL_ADDRESS"}),
    )
    assert (
        engine.evaluate(detection("a@b.com", "EMAIL_ADDRESS"), authorized_medium).action
        == PolicyAction.ALLOW
    )

    authorized_high = PolicyContext(
        source="mcp_tool_args",
        destination="mcp_tool",
        provider="github",
        authorized=True,
        authorized_entities=frozenset({"PAN_NUMBER"}),
    )
    assert (
        engine.evaluate(detection("PAN ABCPD1234E", "PAN_NUMBER"), authorized_high).action
        == PolicyAction.BLOCK
    )
    approved_high = PolicyContext(
        source="mcp_tool_args",
        destination="mcp_tool",
        provider="github",
        authorized=True,
        authorized_entities=frozenset({"PAN_NUMBER"}),
        approved=True,
    )
    assert (
        engine.evaluate(detection("PAN ABCPD1234E", "PAN_NUMBER"), approved_high).action
        == PolicyAction.ALLOW
    )


def test_logs_tool_results_and_responses_redact_high_risk():
    engine = PIIPolicyEngine()
    aadhaar = detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER")
    email = detection("a@b.com", "EMAIL_ADDRESS")
    assert (
        engine.evaluate(
            aadhaar,
            PolicyContext(source="log", destination="log"),
        ).action
        == PolicyAction.REDACT
    )
    assert (
        engine.evaluate(
            aadhaar,
            PolicyContext(source="mcp_tool_result", destination="tool_result"),
        ).action
        == PolicyAction.REDACT
    )
    assert (
        engine.evaluate(
            aadhaar,
            PolicyContext(source="assistant_response", destination="assistant_response"),
        ).action
        == PolicyAction.REDACT
    )
    assert (
        engine.evaluate(
            email,
            PolicyContext(source="assistant_response", destination="assistant_response"),
        ).action
        == PolicyAction.REDACT
    )
    assert (
        engine.evaluate(
            aadhaar,
            PolicyContext(
                source="assistant_response",
                destination="assistant_response",
                authorized=True,
                authorized_entities=frozenset({"AADHAAR_NUMBER"}),
            ),
        ).action
        == PolicyAction.ALLOW
    )


def test_memory_policy_blocks_sensitive_and_allows_explicit_profile():
    engine = PIIPolicyEngine()
    aadhaar = detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER")
    email = detection("a@b.com", "EMAIL_ADDRESS")
    name = detection("my name is Priyansh", "PERSON")
    auto_context = PolicyContext(source="memory_write", destination="memory", operation="memory_write")
    explicit_context = PolicyContext(
        source="memory_write",
        destination="memory",
        operation="memory_write_explicit",
        authorized=True,
    )
    assert engine.evaluate(aadhaar, explicit_context).action == PolicyAction.BLOCK
    assert engine.evaluate(email, explicit_context).action == PolicyAction.BLOCK
    assert engine.evaluate(name, explicit_context).action == PolicyAction.ALLOW
    assert engine.evaluate(name, auto_context).action == PolicyAction.BLOCK


def test_operation_share_requires_approval_unless_approved_authorized():
    engine = PIIPolicyEngine()
    aadhaar = detection("Aadhaar: 2345 6789 0123", "AADHAAR_NUMBER")
    context = PolicyContext(
        source="export",
        destination="internal",
        operation="share",
    )
    assert engine.evaluate(aadhaar, context).action == PolicyAction.REQUIRE_APPROVAL
    approved = PolicyContext(
        source="export",
        destination="internal",
        operation="share",
        authorized=True,
        authorized_entities=frozenset({"AADHAAR_NUMBER"}),
        approved=True,
    )
    assert engine.evaluate(aadhaar, approved).action == PolicyAction.ALLOW


def test_policy_configuration_risk_override_and_disabled(monkeypatch):
    email = detection("a@b.com", "EMAIL_ADDRESS")
    context = PolicyContext(source="assistant_response", destination="assistant_response")
    engine = PIIPolicyEngine(risk_overrides={"EMAIL_ADDRESS": RiskLevel.CRITICAL})
    assert engine.evaluate(email, context).action == PolicyAction.REDACT

    monkeypatch.setattr(settings, "pii_guardrails_enabled", False)
    assert PIIPolicyEngine().evaluate(email, context).action == PolicyAction.ALLOW

    monkeypatch.setattr(settings, "pii_guardrails_enabled", True)
    monkeypatch.setattr(settings, "pii_default_action", "bogus")
    unknown = Detection(
        entity_type="USER_CONTROLLED_LABEL",
        start=0,
        end=1,
        confidence=0.99,
        risk_level="high",
    )
    assert (
        PIIPolicyEngine()
        .evaluate(unknown, PolicyContext(source="other", destination="other"))
        .action
        == PolicyAction.REDACT
    )
