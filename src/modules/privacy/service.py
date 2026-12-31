"""Central privacy service used by chat, tools, memory and logging paths."""

from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import logging
from typing import Any

from core.config import settings
from modules.privacy.detector import PIIDetector, pii_detector
from modules.privacy.policy import PIIPolicyEngine
from modules.privacy.redactor import (
    _try_parse_json,
    redact_text,
    restore_placeholders_in_value,
)
from modules.privacy.schemas import (
    Detection,
    PolicyAction,
    PolicyContext,
    PolicyDecision,
    PrivacyResult,
)

logger = logging.getLogger(__name__)

_TRUSTED_NAME_SOURCES = frozenset({"llm_request", "assistant_response", "conversation"})
_TRUSTED_NAME_DESTINATIONS = frozenset(
    {"external_llm", "llm", "assistant_response", "response", "conversation"}
)

_in_log_filter: ContextVar[bool] = ContextVar("_in_privacy_log_filter", default=False)
_STANDARD_LOG_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
    }
)


@dataclass
class PrivacyValueResult:
    value: Any
    detections: list[Detection] = field(default_factory=list)
    decisions: list[PolicyDecision] = field(default_factory=list)
    blocked: bool = False
    redacted: bool = False
    replacements: dict[str, str] = field(default_factory=dict)


class PrivacyService:
    def __init__(
        self,
        *,
        detector: PIIDetector | None = None,
        policy: PIIPolicyEngine | None = None,
    ) -> None:
        self.detector = detector or pii_detector
        self.policy = policy or PIIPolicyEngine()

    def _record(
        self,
        detections: list[Detection] | tuple[Detection, ...],
        decisions: list[PolicyDecision] | tuple[PolicyDecision, ...],
        *,
        source: str,
    ) -> None:
        if not detections or not decisions:
            return
        grouped: dict[tuple[str, str, str], int] = {}
        for decision in decisions:
            key = (
                decision.detection.entity_type,
                decision.detection.risk_level,
                decision.action.value,
            )
            grouped[key] = grouped.get(key, 0) + 1
        for (entity_type, risk_level, action), count in grouped.items():
            logger.info(
                "pii_detected entity_type=%s risk_level=%s action=%s source=%s count=%d",
                entity_type,
                risk_level,
                action,
                source,
                count,
            )

    def scan(
        self,
        text: str | None,
        *,
        min_confidence: float | None = None,
    ) -> list[Detection]:
        return self.detector.detect(text, min_confidence=min_confidence)

    def record_decisions(
        self,
        detections: list[Detection] | tuple[Detection, ...],
        decisions: list[PolicyDecision] | tuple[PolicyDecision, ...],
        *,
        source: str,
    ) -> None:
        self._record(detections, decisions, source=source)

    def _decision_for_detection(
        self,
        detection: Detection,
        text: str,
        context: PolicyContext,
    ) -> PolicyDecision:
        if (
            detection.entity_type == "PERSON"
            and context.trusted_names
            and context.source.casefold() in _TRUSTED_NAME_SOURCES
            and context.destination.casefold() in _TRUSTED_NAME_DESTINATIONS
        ):
            value = text[detection.start:detection.end]
            trusted = {name.casefold() for name in context.trusted_names}
            if value.casefold() in trusted:
                return PolicyDecision(
                    detection=detection,
                    action=PolicyAction.ALLOW,
                    reason="conversation_self_identification",
                )
        return self.policy.evaluate(detection, context)

    def _evaluate_detections(
        self,
        detections: list[Detection],
        text: str,
        context: PolicyContext,
    ) -> list[PolicyDecision]:
        return [
            self._decision_for_detection(detection, text, context)
            for detection in detections
        ]

    def protect_text(
        self,
        text: str,
        *,
        context: PolicyContext | None = None,
        placeholders: bool = False,
        mapping: dict[str, str] | None = None,
        log: bool = True,
        fail_closed: bool = True,
    ) -> PrivacyResult:
        if not isinstance(text, str) or not text:
            return PrivacyResult(text=text if isinstance(text, str) else "")
        if not settings.pii_guardrails_enabled:
            return PrivacyResult(text=text)
        context = context or PolicyContext()
        try:
            detections = self.detector.detect(text)
            if not detections:
                return PrivacyResult(text=text)
            decisions = self._evaluate_detections(detections, text, context)
            result = redact_text(
                text,
                detections,
                decisions=decisions,
                placeholders=placeholders,
                mapping=mapping,
            )
            if log:
                self._record(detections, decisions, source=context.source)
            blocked = any(
                decision.action
                in {PolicyAction.BLOCK, PolicyAction.REQUIRE_APPROVAL}
                for decision in decisions
            )
            return PrivacyResult(
                text=result.text,
                detections=tuple(detections),
                decisions=tuple(decisions),
                blocked=blocked,
                redacted=result.text != text,
                replacements=result.replacements or mapping or {},
            )
        except Exception:
            logger.warning(
                "pii.protection_failed source=%s error_type=privacy",
                context.source,
            )
            if fail_closed:
                return PrivacyResult(
                    text="[REDACTED_PRIVACY_SCAN_UNAVAILABLE]",
                    blocked=True,
                    redacted=True,
                )
            return PrivacyResult(text=text)

    def _protect_value(
        self,
        value: Any,
        *,
        context: PolicyContext,
        placeholders: bool,
        mapping: dict[str, str],
        log: bool,
    ) -> tuple[Any, list[Detection], list[PolicyDecision], bool, bool]:
        if isinstance(value, str):
            if not value:
                return value, [], [], False, False
            parsed = _try_parse_json(value)
            if isinstance(parsed, (dict, list)):
                inner = self.protect_value(
                    parsed,
                    context=context,
                    placeholders=placeholders,
                    mapping=mapping,
                    log=log,
                )
                if inner.redacted or inner.blocked:
                    return (
                        json.dumps(inner.value, ensure_ascii=False),
                        inner.detections,
                        inner.decisions,
                        inner.blocked,
                        inner.redacted,
                    )
                return (
                    value,
                    inner.detections,
                    inner.decisions,
                    inner.blocked,
                    inner.redacted,
                )
            result = self.protect_text(
                value,
                context=context,
                placeholders=placeholders,
                mapping=mapping,
                log=log,
            )
            return (
                result.text,
                list(result.detections),
                list(result.decisions),
                result.blocked,
                result.redacted,
            )
        if isinstance(value, dict):
            detections: list[Detection] = []
            decisions: list[PolicyDecision] = []
            blocked = False
            redacted = False
            new_value: dict[Any, Any] = {}
            for key, item in value.items():
                new_item, d, dec, b, r = self._protect_value(
                    item,
                    context=context,
                    placeholders=placeholders,
                    mapping=mapping,
                    log=log,
                )
                new_value[key] = new_item
                detections.extend(d)
                decisions.extend(dec)
                blocked = blocked or b
                redacted = redacted or r
            return new_value, detections, decisions, blocked, redacted
        if isinstance(value, (list, tuple)):
            detections = []
            decisions = []
            blocked = False
            redacted = False
            items = []
            for item in value:
                new_item, d, dec, b, r = self._protect_value(
                    item,
                    context=context,
                    placeholders=placeholders,
                    mapping=mapping,
                    log=log,
                )
                items.append(new_item)
                detections.extend(d)
                decisions.extend(dec)
                blocked = blocked or b
                redacted = redacted or r
            return (
                items if isinstance(value, list) else tuple(items),
                detections,
                decisions,
                blocked,
                redacted,
            )
        if isinstance(value, bool) or value is None:
            return value, [], [], False, False
        if isinstance(value, (int, float)):
            text_value = str(value)
            detections = self.detector.detect(text_value)
            if not detections:
                return value, [], [], False, False
            result = self.protect_text(
                text_value,
                context=context,
                placeholders=placeholders,
                mapping=mapping,
                log=log,
            )
            return (
                result.text if result.redacted else value,
                list(result.detections),
                list(result.decisions),
                result.blocked,
                result.redacted,
            )
        return value, [], [], False, False

    def protect_value(
        self,
        value: Any,
        *,
        context: PolicyContext | None = None,
        placeholders: bool = False,
        mapping: dict[str, str] | None = None,
        log: bool = True,
        fail_closed: bool = True,
    ) -> PrivacyValueResult:
        if not settings.pii_guardrails_enabled:
            return PrivacyValueResult(value=value)
        context = context or PolicyContext()
        mapping = mapping if mapping is not None else {}
        try:
            (
                new_value,
                detections,
                decisions,
                blocked,
                redacted,
            ) = self._protect_value(
                value,
                context=context,
                placeholders=placeholders,
                mapping=mapping,
                log=log,
            )
            if log and detections:
                self._record(detections, decisions, source=context.source)
            return PrivacyValueResult(
                value=new_value,
                detections=detections,
                decisions=decisions,
                blocked=blocked,
                redacted=redacted,
                replacements=mapping,
            )
        except Exception:
            logger.warning(
                "pii.value_protection_failed source=%s error_type=privacy",
                context.source,
            )
            if fail_closed:
                return PrivacyValueResult(
                    value="[REDACTED_PRIVACY_SCAN_UNAVAILABLE]",
                    blocked=True,
                    redacted=True,
                    replacements=mapping,
                )
            return PrivacyValueResult(value=value)

    def inspect_user_input(self, text: str) -> PrivacyResult:
        context = PolicyContext(
            source="user_input",
            destination="user_input",
        )
        result = self.protect_text(
            text,
            context=context,
            log=True,
        )
        # Incoming user text is preserved for the authorized task.
        return PrivacyResult(
            text=text,
            detections=result.detections,
            decisions=result.decisions,
            blocked=result.blocked,
            redacted=False,
            replacements={},
        )

    def protect_tool_arguments(
        self,
        arguments: Any,
        *,
        provider: str | None,
        operation: str = "mcp_tool_read",
    ) -> PrivacyValueResult:
        normalized_provider = (provider or "").casefold()
        destination = (
            "public_search"
            if normalized_provider == "tavily"
            else "mcp_tool"
        )
        context = PolicyContext(
            source="mcp_tool_args",
            destination=destination,
            operation=operation,
            provider=provider,
        )
        result = self.protect_value(
            arguments,
            context=context,
            placeholders=False,
            log=True,
            fail_closed=True,
        )
        blocked = result.blocked or any(
            decision.action != PolicyAction.ALLOW
            for decision in result.decisions
        )
        return PrivacyValueResult(
            value=result.value,
            detections=result.detections,
            decisions=result.decisions,
            blocked=blocked,
            redacted=result.redacted,
            replacements=result.replacements,
        )

    def protect_tool_result(
        self,
        text: str,
        *,
        provider: str | None = None,
        tool_name: str | None = None,
    ) -> PrivacyResult:
        context = PolicyContext(
            source="mcp_tool_result",
            destination="tool_result",
            operation="tool_result",
            provider=provider,
        )
        return self.protect_text(
            text,
            context=context,
            placeholders=False,
            log=True,
            fail_closed=True,
        )

    def protect_assistant_response(
        self,
        text: str,
        *,
        authorized: bool = False,
        authorized_entities: frozenset[str] = frozenset(),
        trusted_names: frozenset[str] = frozenset(),
    ) -> PrivacyResult:
        if not settings.pii_response_redaction_enabled:
            return PrivacyResult(text=text)
        context = PolicyContext(
            source="assistant_response",
            destination="assistant_response",
            authorized=authorized,
            authorized_entities=authorized_entities,
            trusted_names=frozenset(trusted_names),
        )
        return self.protect_text(
            text,
            context=context,
            placeholders=False,
            log=True,
            fail_closed=True,
        )

    def protect_stream_segment(
        self,
        text: str,
        *,
        context_prefix: str = "",
        trusted_names: frozenset[str] = frozenset(),
        log: bool = False,
    ) -> PrivacyResult:
        """Redact a verified-safe-prefix slice with bounded lookbehind context.

        Streaming callers only pass text after boundary holdback, so a partial
        identifier is never passed here. The prefix is used solely to preserve
        context-aware recognizers (for example phone or account labels that
        appeared in the previous released text).
        """
        if not text or not settings.pii_response_redaction_enabled:
            return PrivacyResult(text=text)
        if not settings.pii_guardrails_enabled:
            return PrivacyResult(text=text)
        context = PolicyContext(
            source="assistant_response",
            destination="assistant_response",
            trusted_names=frozenset(trusted_names),
        )
        try:
            combined = f"{context_prefix}{text}"
            detections = self.detector.detect(combined, raise_on_error=True)
            if not detections:
                return PrivacyResult(text=text)
            offset = len(context_prefix)
            local_detections: list[Detection] = []
            for detection in detections:
                if detection.end <= offset or detection.start >= len(combined):
                    continue
                start = max(detection.start, offset) - offset
                end = min(detection.end, len(combined)) - offset
                if end <= start:
                    continue
                local_detections.append(
                    Detection(
                        entity_type=detection.entity_type,
                        start=start,
                        end=end,
                        confidence=detection.confidence,
                        risk_level=detection.risk_level,
                        recommended_action=detection.recommended_action,
                    )
                )
            if not local_detections:
                return PrivacyResult(text=text)
            decisions = self._evaluate_detections(
                local_detections,
                text,
                context,
            )
            result = redact_text(
                text,
                local_detections,
                decisions=decisions,
                placeholders=False,
            )
            if log:
                self._record(
                    local_detections,
                    decisions,
                    source="assistant_response",
                )
            blocked = any(
                decision.action
                in {PolicyAction.BLOCK, PolicyAction.REQUIRE_APPROVAL}
                for decision in decisions
            )
            return PrivacyResult(
                text=result.text,
                detections=tuple(local_detections),
                decisions=tuple(decisions),
                blocked=blocked,
                redacted=result.text != text,
                replacements=result.replacements,
            )
        except Exception:
            logger.warning(
                "pii.protection_failed source=assistant_response error_type=privacy",
            )
            return PrivacyResult(
                text="[REDACTED_PRIVACY_SCAN_UNAVAILABLE]",
                blocked=True,
                redacted=True,
            )

    def redact_assistant_chunk(
        self,
        text: str,
        *,
        trusted_names: frozenset[str] = frozenset(),
    ) -> str:
        """Single-chunk helper for non-boundary-aware callers.

        Streaming paths must use ``StreamingPIIRedactor`` so identifiers split
        across chunks are held until verified.
        """
        if not text or not settings.pii_response_redaction_enabled:
            return text
        return self.protect_stream_segment(
            text,
            trusted_names=trusted_names,
        ).text

    def screen_memory_write(
        self,
        content: str,
        *,
        explicit: bool = False,
    ) -> PrivacyResult:
        if not settings.pii_memory_protection:
            return PrivacyResult(text=content)
        context = PolicyContext(
            source="memory_write",
            destination="memory",
            operation="memory_write_explicit" if explicit else "memory_write",
            authorized=explicit,
        )
        return self.protect_text(
            content,
            context=context,
            placeholders=False,
            log=True,
            fail_closed=True,
        )

    def filter_memory_retrieval(self, content: str) -> PrivacyResult:
        if not settings.pii_memory_protection:
            return PrivacyResult(text=content)
        context = PolicyContext(
            source="memory_retrieval",
            destination="memory_retrieval",
        )
        return self.protect_text(
            content,
            context=context,
            placeholders=False,
            log=True,
            fail_closed=True,
        )

    def redact_for_log(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return "" if not isinstance(text, str) else text
        if not settings.pii_log_redaction_enabled or not settings.pii_guardrails_enabled:
            return text
        try:
            detections = self.detector.detect(text)
            if not detections:
                return text
            decisions = [
                PolicyDecision(
                    detection=detection,
                    action=PolicyAction.REDACT,
                    reason="log_redaction",
                )
                for detection in detections
            ]
            return redact_text(
                text,
                detections,
                decisions=decisions,
                placeholders=False,
            ).text
        except Exception:
            return "[REDACTED_LOG_CONTENT]"

    def sanitize_log_payload(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_for_log(value)
        if isinstance(value, dict):
            return {
                key: self.sanitize_log_payload(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.sanitize_log_payload(item) for item in value]
        return value

    def restore_value(self, value: Any, mapping: dict[str, str]) -> Any:
        return restore_placeholders_in_value(value, mapping)

    def policy_evaluate(
        self,
        detections: list[Detection],
        context: PolicyContext,
    ) -> list[PolicyDecision]:
        return self.policy.evaluate_all(detections, context)


privacy_service = PrivacyService()


class PIILogRedactionFilter(logging.Filter):
    """Redact PII from log messages, args and extra fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not settings.pii_log_redaction_enabled or not settings.pii_guardrails_enabled:
            return True
        if _in_log_filter.get():
            return True
        token = _in_log_filter.set(True)
        try:
            if isinstance(record.msg, str):
                record.msg = privacy_service.redact_for_log(record.msg)
            if record.args:
                if isinstance(record.args, tuple):
                    record.args = tuple(
                        privacy_service.sanitize_log_payload(arg)
                        for arg in record.args
                    )
                elif isinstance(record.args, dict):
                    record.args = {
                        key: privacy_service.sanitize_log_payload(value)
                        for key, value in record.args.items()
                    }
                else:
                    record.args = privacy_service.sanitize_log_payload(
                        record.args
                    )
            for key, value in list(record.__dict__.items()):
                if key in _STANDARD_LOG_ATTRS:
                    continue
                if isinstance(value, (str, dict, list, tuple)):
                    record.__dict__[key] = privacy_service.sanitize_log_payload(
                        value
                    )
        except Exception:
            record.msg = "[REDACTED_LOG_CONTENT]"
            record.args = None
        finally:
            _in_log_filter.reset(token)
        return True


def install_log_redaction_filter() -> PIILogRedactionFilter:
    log_filter = PIILogRedactionFilter()
    root_logger = logging.getLogger()
    if not any(isinstance(item, PIILogRedactionFilter) for item in root_logger.filters):
        root_logger.addFilter(log_filter)
    for handler in root_logger.handlers:
        if not any(
            isinstance(item, PIILogRedactionFilter) for item in handler.filters
        ):
            handler.addFilter(log_filter)
    return log_filter
