"""Conversation-scoped provenance for explicitly self-identified names.

Only names introduced by the authenticated user in a conversational message
with no other high-risk PII are eligible. This context is never persisted and is
never used for logs, tools, documents, memory writes or cross-user requests.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from modules.privacy.detector import pii_detector

_SELF_NAME_PATTERN = re.compile(
    r"(?i:\b(?:my\s+name\s+is|mera\s+naam(?:\s+hai)?"
    r"|मेरा\s+नाम(?:\s+है)?))\s+"
    r"([A-Z][A-Za-z\u0900-\u097F'-]{1,40}"
    r"(?:\s+[A-Z][A-Za-z\u0900-\u097F'-]{1,40})?)"
    r"(?=$|[.!?,;\s])"
)
_MAX_TRUSTED_MESSAGE_CHARS = 400


def extract_trusted_names_from_text(text: str | None) -> frozenset[str]:
    if not isinstance(text, str) or not text.strip():
        return frozenset()
    if len(text) > _MAX_TRUSTED_MESSAGE_CHARS:
        return frozenset()
    matches = list(_SELF_NAME_PATTERN.finditer(text))
    if not matches:
        return frozenset()
    detections = pii_detector.detect(text)
    # A document-like message containing other PII is not trusted as a name
    # introduction. Only PERSON detections may come from a self-introduction.
    if any(detection.entity_type != "PERSON" for detection in detections):
        return frozenset()
    names = {match.group(1).strip() for match in matches}
    return frozenset(name for name in names if name)


def extract_trusted_names_from_messages(messages: Iterable[Any]) -> frozenset[str]:
    names: set[str] = set()
    for message in messages:
        message_type = getattr(message, "type", None)
        if message_type not in {"human", "user"}:
            continue
        content = getattr(message, "content", None)
        if isinstance(content, str):
            names.update(extract_trusted_names_from_text(content))
    return frozenset(names)


async def get_conversation_trusted_names(
    agent: Any,
    thread_id: str,
    current_message: str | None = None,
) -> frozenset[str]:
    """Extract trusted names from this conversation's authenticated human turns."""
    names: set[str] = set()
    get_state = getattr(agent, "aget_state", None)
    # Real compiled graphs expose their checkpointer; lightweight test agents
    # may only implement aget_state for approval metadata and must not receive
    # extra state reads.
    if callable(get_state) and getattr(agent, "checkpointer", None) is not None:
        try:
            snapshot = await get_state(
                {"configurable": {"thread_id": str(thread_id)}}
            )
            values = getattr(snapshot, "values", None)
            if isinstance(values, dict):
                messages = values.get("messages") or []
                names.update(extract_trusted_names_from_messages(messages))
        except Exception:
            names = set()
    if current_message:
        names.update(extract_trusted_names_from_text(current_message))
    return frozenset(names)
