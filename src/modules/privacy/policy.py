"""Central privacy policy engine for PII actions by context."""

from dataclasses import replace

from core.config import settings
from modules.privacy.schemas import (
    CONTACT_ENTITIES,
    Detection,
    ENTITY_RISK,
    MEMORY_FORBIDDEN_ENTITIES,
    PolicyAction,
    PolicyContext,
    PolicyDecision,
    RiskLevel,
)


class PIIPolicyEngine:
    """Classify detections into ALLOW / REDACT / BLOCK / REQUIRE_APPROVAL."""

    def __init__(self, risk_overrides: dict[str, RiskLevel | str] | None = None):
        self._risk_overrides = {
            entity.upper(): RiskLevel(risk)
            for entity, risk in (risk_overrides or {}).items()
        }

    def risk_for(self, detection: Detection) -> RiskLevel:
        override = self._risk_overrides.get(detection.entity_type)
        if override is not None:
            return override
        try:
            return RiskLevel(detection.risk_level)
        except ValueError:
            return ENTITY_RISK.get(detection.entity_type, RiskLevel.HIGH)

    def _decision(
        self,
        detection: Detection,
        action: PolicyAction,
        reason: str,
        risk: RiskLevel,
    ) -> PolicyDecision:
        if risk != detection.risk_level:
            detection = replace(detection, risk_level=risk.value)
        return PolicyDecision(
            detection=detection,
            action=action,
            reason=reason,
        )

    def evaluate(
        self,
        detection: Detection,
        context: PolicyContext | None = None,
    ) -> PolicyDecision:
        context = context or PolicyContext()
        risk = self.risk_for(detection)
        entity = detection.entity_type
        destination = context.destination.lower()
        operation = (context.operation or "").lower()
        source = context.source.lower()
        campaign = context.authorized and entity in context.authorized_entities

        if not settings.pii_guardrails_enabled:
            return self._decision(detection, PolicyAction.ALLOW, "disabled", risk)

        if destination in {"memory", "memory_write"} or source in {"memory", "memory_write"}:
            if entity in MEMORY_FORBIDDEN_ENTITIES:
                return self._decision(
                    detection,
                    PolicyAction.BLOCK,
                    "memory_forbidden_entity",
                    risk,
                )
            if entity in CONTACT_ENTITIES:
                return self._decision(
                    detection,
                    PolicyAction.BLOCK,
                    "memory_contact_requires_consent_and_secure_storage",
                    risk,
                )
            if context.authorized:
                return self._decision(
                    detection,
                    PolicyAction.ALLOW,
                    "explicit_memory_consent",
                    risk,
                )
            return self._decision(
                detection,
                PolicyAction.BLOCK,
                "automatic_memory_pii",
                risk,
            )

        if destination in {"log", "logs", "diagnostics", "trace", "tracing"} or source in {
            "log",
            "logging",
        }:
            return self._decision(
                detection,
                PolicyAction.REDACT,
                "logs_must_not_contain_pii",
                risk,
            )

        if destination in {"mcp_tool", "tool_args"}:
            if entity == "AUTH_SECRET":
                return self._decision(
                    detection,
                    PolicyAction.BLOCK,
                    "credentials_never_sent_to_tools",
                    risk,
                )
            if risk in {RiskLevel.CRITICAL, RiskLevel.HIGH}:
                if campaign and context.approved:
                    return self._decision(
                        detection,
                        PolicyAction.ALLOW,
                        "authorized_approved_tool_transfer",
                        risk,
                    )
                return self._decision(
                    detection,
                    PolicyAction.BLOCK,
                    "high_risk_tool_transfer_blocked",
                    risk,
                )
            if risk == RiskLevel.MEDIUM:
                if campaign:
                    return self._decision(
                        detection,
                        PolicyAction.ALLOW,
                        "authorized_medium_tool_transfer",
                        risk,
                    )
                return self._decision(
                    detection,
                    PolicyAction.REQUIRE_APPROVAL,
                    "medium_risk_tool_transfer_requires_approval",
                    risk,
                )
            return self._decision(detection, PolicyAction.ALLOW, "low_risk", risk)

        if destination in {"public_search", "web_search"}:
            if risk in {RiskLevel.CRITICAL, RiskLevel.HIGH}:
                return self._decision(
                    detection,
                    PolicyAction.BLOCK,
                    "high_risk_public_search_blocked",
                    risk,
                )
            if risk == RiskLevel.MEDIUM:
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "contact_pii_not_sent_to_public_search",
                    risk,
                )
            return self._decision(detection, PolicyAction.ALLOW, "low_risk", risk)

        if destination in {"external_llm", "llm", "summarization"}:
            if entity == "AUTH_SECRET":
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "credentials_never_sent_to_llm",
                    risk,
                )
            if campaign:
                return self._decision(
                    detection,
                    PolicyAction.ALLOW,
                    "authorized_purpose_exception",
                    risk,
                )
            if not settings.pii_external_llm_redaction:
                return self._decision(
                    detection,
                    PolicyAction.ALLOW,
                    "external_llm_redaction_disabled",
                    risk,
                )
            if risk == RiskLevel.LOW:
                return self._decision(detection, PolicyAction.ALLOW, "low_risk", risk)
            return self._decision(
                detection,
                PolicyAction.REDACT,
                "external_llm_pii_redacted",
                risk,
            )

        if destination in {"tool_result", "mcp_tool_result"}:
            if entity == "AUTH_SECRET":
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "secret_in_tool_result_redacted",
                    risk,
                )
            if campaign:
                return self._decision(
                    detection,
                    PolicyAction.ALLOW,
                    "authorized_tool_result_context",
                    risk,
                )
            if risk in {RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM}:
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "third_party_tool_result_pii_redacted",
                    risk,
                )
            return self._decision(detection, PolicyAction.ALLOW, "low_risk", risk)

        if destination in {"assistant_response", "response"} or source == "assistant_response":
            if entity == "AUTH_SECRET":
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "secret_in_assistant_response",
                    risk,
                )
            if campaign:
                return self._decision(
                    detection,
                    PolicyAction.ALLOW,
                    "authorized_response_exception",
                    risk,
                )
            if risk in {
                RiskLevel.CRITICAL,
                RiskLevel.HIGH,
                RiskLevel.MEDIUM,
            }:
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "response_pii_masked",
                    risk,
                )
            return self._decision(detection, PolicyAction.ALLOW, "normal_response", risk)

        if destination in {"memory_retrieval", "memory_inject"}:
            if risk in {RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM}:
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "retrieved_memory_pii_filtered",
                    risk,
                )
            return self._decision(detection, PolicyAction.ALLOW, "low_risk", risk)

        if destination == "approval_ui":
            if risk in {RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM}:
                return self._decision(
                    detection,
                    PolicyAction.REDACT,
                    "approval_display_pii_redacted",
                    risk,
                )
            return self._decision(detection, PolicyAction.ALLOW, "low_risk", risk)

        if operation in {"share", "export", "third_party_transfer"} and risk in {
            RiskLevel.CRITICAL,
            RiskLevel.HIGH,
        }:
            if context.approved and campaign:
                return self._decision(
                    detection,
                    PolicyAction.ALLOW,
                    "authorized_approved_external_share",
                    risk,
                )
            return self._decision(
                detection,
                PolicyAction.REQUIRE_APPROVAL,
                "external_share_requires_approval",
                risk,
            )

        if destination in {"user_input", "internal"}:
            return self._decision(detection, PolicyAction.ALLOW, "input_preserved", risk)

        if campaign:
            return self._decision(
                detection,
                PolicyAction.ALLOW,
                "authorized_purpose_exception",
                risk,
            )

        configured = settings.pii_default_action.strip().lower()
        try:
            action = PolicyAction(configured)
        except ValueError:
            action = PolicyAction.REDACT
        return self._decision(detection, action, "default_policy", risk)

    def evaluate_all(
        self,
        detections: list[Detection] | tuple[Detection, ...],
        context: PolicyContext | None = None,
    ) -> list[PolicyDecision]:
        return [self.evaluate(detection, context) for detection in detections]
