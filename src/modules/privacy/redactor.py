"""Overlapping-safe PII redaction and nested-value helpers."""

from dataclasses import dataclass, field
import json
from typing import Any

from modules.privacy.schemas import (
    Detection,
    PolicyAction,
    PolicyContext,
    PolicyDecision,
    RiskLevel,
)

_RISK_ORDER = {
    RiskLevel.LOW.value: 1,
    RiskLevel.MEDIUM.value: 2,
    RiskLevel.HIGH.value: 3,
    RiskLevel.CRITICAL.value: 4,
}


@dataclass
class RedactionResult:
    text: str
    detections: tuple[Detection, ...] = ()
    replacements: dict[str, str] = field(default_factory=dict)


def merge_detections(
    text: str,
    detections: list[Detection] | tuple[Detection, ...],
) -> list[Detection]:
    """Merge overlapping spans so no raw slice can leak between replacements."""
    ordered = sorted(
        (
            detection
            for detection in detections
            if 0 <= detection.start < detection.end <= len(text)
        ),
        key=lambda item: (item.start, -item.end, -item.confidence),
    )
    merged: list[Detection] = []
    for detection in ordered:
        if not merged:
            merged.append(detection)
            continue
        previous = merged[-1]
        if detection.start < previous.end:
            previous_priority = (
                _RISK_ORDER.get(previous.risk_level, 0),
                previous.confidence,
                previous.end - previous.start,
            )
            current_priority = (
                _RISK_ORDER.get(detection.risk_level, 0),
                detection.confidence,
                detection.end - detection.start,
            )
            winner = previous if previous_priority >= current_priority else detection
            other = detection if winner is previous else previous
            risk_level = (
                winner.risk_level
                if _RISK_ORDER.get(winner.risk_level, 0)
                >= _RISK_ORDER.get(other.risk_level, 0)
                else other.risk_level
            )
            merged[-1] = Detection(
                entity_type=winner.entity_type,
                start=min(previous.start, detection.start),
                end=max(previous.end, detection.end),
                confidence=max(previous.confidence, detection.confidence),
                risk_level=risk_level,
                recommended_action=winner.recommended_action,
            )
        else:
            merged.append(detection)
    return merged


def _placeholder_token(
    entity_type: str,
    *,
    text: str,
    mapping: dict[str, str],
) -> str:
    index = 1
    while True:
        token = f"[{entity_type}_{index}]"
        if token not in mapping and token not in text:
            return token
        index += 1


def redact_text(
    text: str,
    detections: list[Detection] | tuple[Detection, ...],
    *,
    decisions: list[PolicyDecision] | None = None,
    placeholders: bool = False,
    mapping: dict[str, str] | None = None,
) -> RedactionResult:
    if not isinstance(text, str) or not text:
        return RedactionResult(text=text if isinstance(text, str) else "")

    decision_by_span: dict[tuple[int, int, str], PolicyDecision] = {}
    if decisions:
        for decision in decisions:
            detection = decision.detection
            decision_by_span[(detection.start, detection.end, detection.entity_type)] = decision

    merged = merge_detections(text, detections)
    if not merged:
        return RedactionResult(text=text)

    mapping = mapping if mapping is not None else {}
    output: list[str] = []
    cursor = 0
    effective: list[Detection] = []
    for detection in merged:
        if detection.start < cursor:
            continue
        decision = decision_by_span.get(
            (detection.start, detection.end, detection.entity_type)
        )
        if decision is not None and decision.action == PolicyAction.ALLOW:
            continue
        output.append(text[cursor:detection.start])
        if placeholders:
            token = _placeholder_token(
                detection.entity_type,
                text=text,
                mapping=mapping,
            )
            mapping[token] = text[detection.start:detection.end]
            output.append(token)
        else:
            output.append(f"[REDACTED_{detection.entity_type}]")
        effective.append(detection)
        cursor = detection.end
    output.append(text[cursor:])
    return RedactionResult(
        text="".join(output),
        detections=tuple(effective),
        replacements=mapping,
    )


def restore_placeholders(text: str, mapping: dict[str, str]) -> str:
    if not isinstance(text, str) or not mapping:
        return text
    restored = text
    for token in sorted(mapping, key=len, reverse=True):
        restored = restored.replace(token, mapping[token])
    return restored


def restore_placeholders_in_value(value: Any, mapping: dict[str, str]) -> Any:
    if not mapping:
        return value
    if isinstance(value, str):
        return restore_placeholders(value, mapping)
    if isinstance(value, list):
        return [restore_placeholders_in_value(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(restore_placeholders_in_value(item, mapping) for item in value)
    if isinstance(value, dict):
        return {
            key: restore_placeholders_in_value(item, mapping)
            for key, item in value.items()
        }
    return value


def _try_parse_json(value: str) -> Any | None:
    stripped = value.strip()
    if len(stripped) < 2 or stripped[0] not in "[{" or stripped[-1] not in "]}":
        return None
    try:
        return json.loads(stripped)
    except (ValueError, TypeError, RecursionError):
        return None


def redaction_label(entity_type: str) -> str:
    return f"[REDACTED_{entity_type}]"
