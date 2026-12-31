"""Boundary-aware streaming PII inspection for assistant output.

An SSE/model stream can split a sensitive identifier across any number of
chunks. This redactor holds back a conservative suffix that could still become
part of an identifier, redacts only verified prefixes, and clears all pending
state on completion, cancellation or failure.
"""

from __future__ import annotations

import re
from typing import Any

from core.config import settings
from modules.privacy.service import privacy_service

MAX_STREAM_BUFFER_CHARS = 4096
CONTEXT_LOOKBEHIND_CHARS = 80
_NUMERIC_STREAM_CHARS = frozenset("0123456789+-./() ")
_SENSITIVE_NUMERIC_CONTEXT = (
    "aadhaar",
    "aadhar",
    "आधार",
    "pan",
    "phone",
    "mobile",
    "call",
    "contact",
    "account",
    "card",
    "upi",
    "vpa",
    "ifsc",
    "passport",
    "uidai",
    "driving",
    "licence",
    "license",
    "voter",
    "दूरभाष",
    "फोन",
)
_INCOMPLETE_SECRET_RE = re.compile(
    r"(?i)(?:gh[pousr]_|github_pat_|sk-|AKIA|Bearer\s+)"
    r"[A-Za-z0-9_\-./+=]{1,}"
)
_INCOMPLETE_AT_RE = re.compile(
    r"(?<![\w.+-])([A-Za-z0-9._%+-]{1,}@[A-Za-z0-9-]{1,}"
    r"(?:\.[A-Za-z0-9-]+)*)(?![\w-])"
)
_INCOMPLETE_PAN_RE = re.compile(
    r"(?<![A-Z0-9])([A-Z]{5}\d{1,4}[A-Z]?)(?![A-Z0-9])"
)
_NUMERIC_SEQUENCE_RE = re.compile(r"[+\d][\d\s\-./()]{2,}\d")


class StreamingPIIError(RuntimeError):
    """Fail-closed streaming privacy error; no buffered text is emitted."""


def _has_sensitive_numeric_context(value: str) -> bool:
    lowered = value.casefold()
    for keyword in _SENSITIVE_NUMERIC_CONTEXT:
        if re.search(
            rf"(?<!\w){re.escape(keyword)}(?!\w)",
            lowered,
        ):
            return True
    return False


def _redact_incomplete_candidates(text: str, context_prefix: str) -> str:
    """Fail closed on truncated identifier-like suffixes at final flush."""
    if not text:
        return text
    context = f"{context_prefix}{text}"
    text = _INCOMPLETE_SECRET_RE.sub("[REDACTED_AUTH_SECRET]", text)
    text = _INCOMPLETE_AT_RE.sub("[REDACTED_IDENTIFIER]", text)
    if _has_sensitive_numeric_context(context):
        text = _INCOMPLETE_PAN_RE.sub("[REDACTED_PAN_NUMBER]", text)

        def _replace_numeric(match: re.Match[str]) -> str:
            raw = match.group(0)
            if sum(char.isdigit() for char in raw) >= 4:
                return "[REDACTED_SENSITIVE_IDENTIFIER]"
            return raw

        text = _NUMERIC_SEQUENCE_RE.sub(_replace_numeric, text)
    return text


class StreamingPIIRedactor:
    """Hold partial identifier candidates and emit only verified-safe text."""

    def __init__(
        self,
        service: Any = None,
        *,
        trusted_names: frozenset[str] = frozenset(),
        max_buffer_chars: int = MAX_STREAM_BUFFER_CHARS,
        context_chars: int = CONTEXT_LOOKBEHIND_CHARS,
    ) -> None:
        self.service = service or privacy_service
        self.trusted_names = frozenset(trusted_names)
        self.max_buffer_chars = max(1, int(max_buffer_chars))
        self.context_chars = max(0, int(context_chars))
        self._pending = ""
        self._context_prefix = ""
        self._closed = False

    @property
    def buffer_size(self) -> int:
        return len(self._pending)

    @property
    def context_size(self) -> int:
        return len(self._context_prefix)

    def _clear(self) -> None:
        self._pending = ""
        self._context_prefix = ""

    def close(self) -> None:
        """Discard buffered text without emitting it (cancellation/error)."""
        self._clear()
        self._closed = True

    def _detect(self, text: str):
        return self.service.detector.detect(text, raise_on_error=True)

    def _hold_index(self, pending: str, combined: str, detections: list[Any]) -> int:
        """Return the longest raw prefix that cannot extend into a PII match."""
        hold = len(pending)
        combined_end = len(combined)
        context_len = combined_end - len(pending)

        for detection in detections:
            if detection.end >= combined_end:
                local_start = max(0, detection.start - context_len)
                hold = min(hold, local_start)

        # Anything after the last whitespace could become an email/UPI/PAN/
        # secret token once the next chunk supplies the continuation.
        if pending and not pending[-1].isspace():
            start = len(pending) - 1
            while start > 0 and not pending[start - 1].isspace():
                start -= 1
            hold = min(hold, start)

        # Spaced numeric identifiers (Aadhaar, phone, card, DOB) can continue
        # across whitespace; hold the complete trailing numeric run.
        start = len(pending)
        while start > 0 and pending[start - 1] in _NUMERIC_STREAM_CHARS:
            start -= 1
        numeric_suffix = pending[start:]
        if any(char.isdigit() for char in numeric_suffix):
            hold = min(hold, start)

        return max(0, min(hold, len(pending)))

    def _drain(self, *, final: bool) -> str:
        if not self._pending:
            return ""
        if not settings.pii_response_redaction_enabled:
            released = self._pending
            self._pending = ""
            return released

        combined = f"{self._context_prefix}{self._pending}"
        try:
            detections = self._detect(combined)
        except Exception as exc:
            self.close()
            raise StreamingPIIError("Streaming privacy inspection failed") from exc

        context_len = len(self._context_prefix)
        if any(
            detection.start < context_len < detection.end
            for detection in detections
        ):
            # Invariant violation: a prior release split a detected span.
            self.close()
            raise StreamingPIIError("Streaming privacy boundary invariants failed")

        hold = len(self._pending) if final else self._hold_index(
            self._pending,
            combined,
            detections,
        )
        release = self._pending[:hold]
        self._pending = self._pending[hold:]
        if not release:
            return ""

        try:
            result = self.service.protect_stream_segment(
                release,
                context_prefix=self._context_prefix,
                trusted_names=self.trusted_names,
                log=False,
            )
        except Exception as exc:
            self.close()
            raise StreamingPIIError("Streaming privacy redaction failed") from exc
        if result.blocked or result.text == "[REDACTED_PRIVACY_SCAN_UNAVAILABLE]":
            self.close()
            raise StreamingPIIError("Streaming privacy check failed closed")

        emitted = result.text
        if final:
            emitted = _redact_incomplete_candidates(
                emitted,
                self._context_prefix,
            )
        if self.context_chars:
            self._context_prefix = (
                self._context_prefix + emitted
            )[-self.context_chars :]
        else:
            self._context_prefix = ""
        return emitted

    def feed(self, chunk: str) -> str:
        if self._closed:
            raise StreamingPIIError("Streaming privacy filter is closed")
        if not isinstance(chunk, str) or not chunk:
            return ""
        self._pending += chunk
        if len(self._pending) > self.max_buffer_chars:
            self.close()
            raise StreamingPIIError(
                "Streaming privacy buffer exceeded its safety limit"
            )
        return self._drain(final=False)

    def flush(self) -> str:
        """Flush the final verified-safe text and clear all buffered state."""
        if self._closed:
            return ""
        try:
            return self._drain(final=True)
        except Exception:
            self._clear()
            raise
        finally:
            self._pending = ""
            self._context_prefix = ""
