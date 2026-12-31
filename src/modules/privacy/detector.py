"""Reusable local PII detection engine."""

from functools import lru_cache
import logging

from core.config import settings
from modules.privacy.recognizers import recognize_candidates
from modules.privacy.schemas import (
    Detection,
    ENTITY_RISK,
    PolicyAction,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_VALID_ACTIONS = {action.value for action in PolicyAction}
_MAX_CACHE_CHARS = 200_000


def _configured_default_action() -> str:
    configured = settings.pii_default_action.strip().lower()
    if configured in _VALID_ACTIONS:
        return configured
    return PolicyAction.REDACT.value


@lru_cache(maxsize=256)
def _detect_cached(
    text: str,
    min_confidence: float,
    default_action: str,
    strict: bool = False,
) -> tuple[Detection, ...]:
    candidates = recognize_candidates(text, strict=strict)
    best: dict[tuple[str, int, int], Detection] = {}
    for entity_type, start, end, confidence in candidates:
        if confidence < min_confidence:
            continue
        risk = ENTITY_RISK.get(entity_type, RiskLevel.HIGH)
        recommended = (
            PolicyAction.ALLOW.value
            if risk == RiskLevel.LOW
            else default_action
        )
        detection = Detection(
            entity_type=entity_type,
            start=start,
            end=end,
            confidence=confidence,
            risk_level=risk.value,
            recommended_action=recommended,
        )
        key = (entity_type, start, end)
        existing = best.get(key)
        if existing is None or detection.confidence > existing.confidence:
            best[key] = detection
    return tuple(
        sorted(
            best.values(),
            key=lambda item: (item.start, -(item.end - item.start), -item.confidence),
        )
    )


class PIIDetector:
    """Central detector facade; safe to initialize once per process."""

    def __init__(self, *, min_confidence: float | None = None) -> None:
        self.min_confidence = min_confidence

    def detect(
        self,
        text: str | None,
        *,
        min_confidence: float | None = None,
        raise_on_error: bool = False,
    ) -> list[Detection]:
        if not isinstance(text, str) or not text:
            return []
        if not settings.pii_local_detection or not settings.pii_guardrails_enabled:
            return []
        if min_confidence is not None:
            threshold = float(min_confidence)
        elif self.min_confidence is not None:
            threshold = float(self.min_confidence)
        else:
            threshold = float(settings.pii_min_confidence)
        default_action = _configured_default_action()
        try:
            if len(text) > _MAX_CACHE_CHARS:
                return list(
                    _detect_cached.__wrapped__(
                        text,
                        threshold,
                        default_action,
                        raise_on_error,
                    )
                )
            return list(
                _detect_cached(
                    text,
                    threshold,
                    default_action,
                    raise_on_error,
                )
            )
        except Exception:
            logger.warning("pii.detector_failed error_type=detection")
            if raise_on_error:
                raise
            return []

    def contains_secret(self, text: str | None) -> bool:
        return any(
            detection.entity_type == "AUTH_SECRET"
            for detection in self.detect(text)
        )


pii_detector = PIIDetector()
