"""Data structures for the centralized PII privacy layer."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PolicyAction(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"
    REQUIRE_APPROVAL = "require_approval"


# Entity categories requested for AgentOS. Unknown entity labels are never
# accepted from user input; only internal recognizers produce these values.
ENTITY_RISK: Mapping[str, RiskLevel] = {
    # Contact information
    "EMAIL_ADDRESS": RiskLevel.MEDIUM,
    "PHONE_NUMBER": RiskLevel.MEDIUM,
    "PERSONAL_CONTACT_DETAILS": RiskLevel.MEDIUM,
    # Personal identity
    "PERSON": RiskLevel.HIGH,
    "DATE_OF_BIRTH": RiskLevel.HIGH,
    "HOME_ADDRESS": RiskLevel.HIGH,
    "LOCATION": RiskLevel.LOW,
    "PASSPORT_NUMBER": RiskLevel.CRITICAL,
    # Indian government identifiers
    "AADHAAR_NUMBER": RiskLevel.CRITICAL,
    "PAN_NUMBER": RiskLevel.CRITICAL,
    "INDIAN_PASSPORT_NUMBER": RiskLevel.CRITICAL,
    "DRIVING_LICENSE_NUMBER": RiskLevel.CRITICAL,
    "VOTER_ID": RiskLevel.CRITICAL,
    # Financial information
    "CREDIT_CARD": RiskLevel.CRITICAL,
    "BANK_ACCOUNT_NUMBER": RiskLevel.HIGH,
    "IFSC_CODE": RiskLevel.HIGH,
    "UPI_ID": RiskLevel.HIGH,
    "FINANCIAL_IDENTIFIERS": RiskLevel.HIGH,
    # Digital identifiers
    "IP_ADDRESS": RiskLevel.LOW,
    "PERSONAL_URL": RiskLevel.MEDIUM,
    "USER_IDENTIFIERS": RiskLevel.HIGH,
    # Credentials/secrets (existing AgentOS secret protection)
    "AUTH_SECRET": RiskLevel.CRITICAL,
}

# Entities that may never be persisted automatically in long-term memory.
MEMORY_FORBIDDEN_ENTITIES = frozenset(
    {
        "AUTH_SECRET",
        "AADHAAR_NUMBER",
        "PAN_NUMBER",
        "PASSPORT_NUMBER",
        "INDIAN_PASSPORT_NUMBER",
        "DRIVING_LICENSE_NUMBER",
        "VOTER_ID",
        "CREDIT_CARD",
        "BANK_ACCOUNT_NUMBER",
        "IFSC_CODE",
        "UPI_ID",
        "FINANCIAL_IDENTIFIERS",
        "HOME_ADDRESS",
        "DATE_OF_BIRTH",
    }
)

CONTACT_ENTITIES = frozenset(
    {
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "PERSONAL_CONTACT_DETAILS",
        "PERSONAL_URL",
    }
)


@dataclass(frozen=True)
class Detection:
    entity_type: str
    start: int
    end: int
    confidence: float
    risk_level: str
    recommended_action: str = "redact"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "confidence": round(self.confidence, 3),
            "risk_level": self.risk_level,
            "recommended_action": self.recommended_action,
        }


@dataclass(frozen=True)
class PolicyContext:
    source: str = "unknown"
    destination: str = "internal"
    operation: str | None = None
    provider: str | None = None
    authorized: bool = False
    authorized_entities: frozenset[str] = frozenset()
    approved: bool = False
    trusted_names: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PolicyDecision:
    detection: Detection
    action: PolicyAction
    reason: str


@dataclass
class PrivacyResult:
    text: str
    detections: tuple[Detection, ...] = ()
    decisions: tuple[PolicyDecision, ...] = ()
    blocked: bool = False
    redacted: bool = False
    replacements: dict[str, str] = field(default_factory=dict)

    @property
    def action(self) -> PolicyAction:
        if any(d.action == PolicyAction.BLOCK for d in self.decisions):
            return PolicyAction.BLOCK
        if any(
            d.action == PolicyAction.REQUIRE_APPROVAL for d in self.decisions
        ):
            return PolicyAction.REQUIRE_APPROVAL
        if any(d.action == PolicyAction.REDACT for d in self.decisions):
            return PolicyAction.REDACT
        return PolicyAction.ALLOW
