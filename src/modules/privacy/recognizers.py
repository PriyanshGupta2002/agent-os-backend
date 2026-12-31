"""Local PII recognizers with checksum and context validation.

Recognizers are intentionally deterministic (no external API calls). Indian
identifiers use format, checksum, and nearby-keyword validation to reduce false
positives. English and common Hinglish/Devanagari context keywords are included.
"""

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Callable


# Existing AgentOS secret formats, kept compatible with the prior guardrail.
SECRET_PATTERN = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PHONE_CONTEXT = (
    "phone",
    "mobile",
    "call",
    "contact",
    "whatsapp",
    "telephone",
    "tel",
    "cell",
    "number",
    "फोन",
    "मोबाइल",
    "नंबर",
    "संपर्क",
)
_AADHAAR_CONTEXT = ("aadhaar", "aadhar", "आधार", "uidai", "uid")
_UPI_CONTEXT = ("upi", "vpa", "gpay", "phonepe", "paytm", "bhim", "भुगतान")
_UPI_HANDLES = frozenset(
    {
        "ybl",
        "okaxis",
        "oksbi",
        "okhdfcbank",
        "okicici",
        "paytm",
        "apl",
        "upi",
        "axisbank",
        "icici",
        "hdfcbank",
        "sbi",
        "kotak",
        "yesbank",
        "idfcbank",
        "indus",
        "barodampay",
        "federal",
        "airtel",
        "jio",
    }
)
_PASSPORT_CONTEXT = ("passport", "पासपोर्ट")
_INDIA_CONTEXT = ("india", "indian", "भारत", "भारतीय")
_DL_CONTEXT = ("driving", "licence", "license", "dl", "ड्राइविंग", "लाइसेंस")
_VOTER_CONTEXT = ("voter", "epic", "election", "मतदाता", "वोटर")
_BANK_CONTEXT = (
    "account",
    "bank",
    "savings",
    "current account",
    "a/c",
    "ac no",
    "खाता",
    "बैंक",
)
_FINANCIAL_CONTEXT = (
    "financial id",
    "financial identifier",
    "demat",
    "loan account",
    "folio",
    "account id",
)
_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"(?![A-Za-z0-9-])"
)
_PHONE_PATTERN = re.compile(
    r"(?<![\d])(\+?91[\s-]?|0)?([6-9]\d{4}[\s-]?\d{5})(?![\d])"
)
_INTERNATIONAL_PHONE_PATTERN = re.compile(
    r"(?<![\w+])(\+\d{1,3}[\s-]?(?:\d[\s-]?){7,13}\d)(?![\d])"
)
_AADHAAR_PATTERN = re.compile(
    r"(?<!\d)([2-9]\d{3}[ -]?\d{4}[ -]?\d{4})(?!\d|[ -]\d)"
)
_PAN_PATTERN = re.compile(
    r"(?<![A-Z0-9])([A-Z]{5}[0-9]{4}[A-Z])(?![A-Z0-9])"
)
_PASSPORT_PATTERN = re.compile(
    r"(?<![A-Z0-9])([A-Z][0-9]{7})(?![A-Z0-9])"
)
_DL_PATTERN = re.compile(
    r"(?<![A-Z0-9])([A-Z]{2}[\s-]?\d{2}[\s-]?\d{4}[\s-]?\d{7})(?![A-Z0-9])"
)
_VOTER_PATTERN = re.compile(
    r"(?<![A-Z0-9])([A-Z]{3}[0-9]{7})(?![A-Z0-9])"
)
_CREDIT_CARD_PATTERN = re.compile(
    r"(?<!\d)((?:\d[ -]?){12,18}\d)(?!\d)"
)
_BANK_ACCOUNT_PATTERN = re.compile(r"(?<!\d)(\d{9,18})(?!\d)")
_IFSC_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])([A-Z]{4}0[A-Z0-9]{6})(?![A-Za-z0-9])"
)
_UPI_PATTERN = re.compile(
    r"(?<![\w.+-])([A-Za-z0-9._-]{2,}@[A-Za-z]{2,})(?![\w-]|\.[A-Za-z])"
)
_IPV4_PATTERN = re.compile(
    r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])"
)
_DOB_PATTERN = re.compile(
    r"(?i)\b(?:dob|d\.o\.b\.?|date\s+of\s+birth|birth\s*date|born\s+on"
    r"|जन्म\s*(?:तिथि|दिनांक))\b\s*[:=-]?\s*"
    r"(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})"
)
_PERSON_TITLE_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"
)
_PERSON_LABEL_PATTERN = re.compile(
    r"(?i)\b(?:full\s+name|name|नाम)\s*[:=-]\s*([A-Z][A-Za-z\u0900-\u097F .'-]{1,60})"
)
_PERSON_MY_NAME_PATTERN = re.compile(
    r"(?i:\b(?:my\s+name\s+is|mera\s+naam(?:\s+hai)?"
    r"|मेरा\s+नाम(?:\s+है)?))\s*"
    r"([A-Z][A-Za-z\u0900-\u097F]+(?:\s+[A-Z][A-Za-z\u0900-\u097F]+)?)"
)
_HOME_ADDRESS_PATTERN = re.compile(
    r"(?i)\b(?:home\s+address|address|residing\s+at|residence|पता|निवास)\b"
    r"\s*[:=-]?\s*([^;\n]{5,120})"
)
_LOCATION_PATTERN = re.compile(
    r"(?i)\b(?:location|currently\s+(?:living|based)\s+in|based\s+in"
    r"|living\s+in|नगर|शहर)\b\s*[:=-]?\s*([A-Za-z\u0900-\u097F ]{2,50})"
)
_CONTACT_PATTERN = re.compile(
    r"(?i)\b(?:(?:contact\s+details|reach\s+me\s+at|मुझसे\s*संपर्क)\b"
    r"\s*[:=-]?|contact\s*[:=-])\s*([^;\n]{5,120})"
)
_USER_ID_PATTERN = re.compile(
    r"(?i)\b(?:user\s*id|username|user\s*name|handle|login\s*id|screen\s*name)\b"
    r"\s*[:=-]\s*([A-Za-z0-9_.@-]{3,50})"
)
_FINANCIAL_ID_PATTERN = re.compile(
    r"(?i)\b(?:financial\s*(?:id|identifier)|demat(?:\s+account)?"
    r"|loan\s+account|folio(?:\s*(?:number|no))?|account\s+id)\b"
    r"\s*[:#=-]?\s*([A-Za-z0-9-]{4,30})"
)
_URL_PATTERN = re.compile(
    r"(?i)\b((?:https?://|www\.)[^\s<>\"']+|"
    r"(?:linkedin\.com/in/|github\.com/|instagram\.com/|twitter\.com/|x\.com/)"
    r"[^\s<>\"']+)"
)
_PERSONAL_URL_CONTEXT = (
    "my website",
    "my portfolio",
    "portfolio",
    "my profile",
    "personal website",
    "social profile",
    "मेरी वेबसाइट",
)
_CREDENTIAL_PATTERN = re.compile(
    r"(?i)\b(?:password|passwd|pwd|api[\s_-]?key|access[\s_-]?token"
    r"|refresh[\s_-]?token|client[\s_-]?secret|private[\s_-]?key|secret)\b"
    r"(?:\s*(?:is|are)\b)?\s*[:=]?\s*[\"']?([^\s\"',;]{4,})"
)
_BEARER_PATTERN = re.compile(
    r"(?i)\bBearer\s+([A-Za-z0-9._~+/-]{20,}=*)"
)


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _has_any_context(context: str, keywords: tuple[str, ...]) -> bool:
    lowered = context.casefold()
    return any(keyword.casefold() in lowered for keyword in keywords)


def _verhoeff_valid(digits: str) -> bool:
    if not digits or not digits.isdigit():
        return False
    checksum = 0
    for index, char in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[index % 8][int(char)]]
    return checksum == 0


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _valid_phone(raw: str, context: str) -> bool:
    digits = _digits(raw)
    if len(digits) < 10 or len(digits) > 15:
        return False
    if raw.startswith("+"):
        return True
    last_ten = digits[-10:]
    if len(last_ten) != 10 or last_ten[0] not in "6789":
        return False
    return True


def _valid_aadhaar(raw: str, context: str) -> bool:
    digits = _digits(raw)
    if len(digits) != 12 or digits[0] not in "23456789":
        return False
    formatted = bool(re.fullmatch(r"[2-9]\d{3}[ -]\d{4}[ -]\d{4}", raw))
    if _verhoeff_valid(digits):
        return True
    return formatted or _has_any_context(context, _AADHAAR_CONTEXT)


def _aadhaar_confidence(raw: str, has_context: bool) -> float:
    digits = _digits(raw)
    if _verhoeff_valid(digits):
        return 0.96 if has_context else 0.9
    if has_context:
        return 0.9
    return 0.78


def _valid_pan(raw: str, context: str) -> bool:
    del context
    value = raw.upper()
    if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", value):
        return False
    return value[3] in "ABCFGHLJPTKZ"


def _valid_passport(raw: str, context: str) -> bool:
    delivery = _has_any_context(context, _PASSPORT_CONTEXT)
    indian = _has_any_context(context, _INDIA_CONTEXT)
    if indian and delivery:
        return False
    return bool(re.fullmatch(r"[A-Z][0-9]{7}", raw.upper()))


def _valid_indian_passport(raw: str, context: str) -> bool:
    return (
        _has_any_context(context, _PASSPORT_CONTEXT)
        and _has_any_context(context, _INDIA_CONTEXT)
        and bool(re.fullmatch(r"[A-Z][0-9]{7}", raw.upper()))
    )


def _valid_credit_card(raw: str, context: str) -> bool:
    del context
    return _luhn_valid(_digits(raw))


def _valid_ipv4(raw: str, context: str) -> bool:
    del context
    parts = raw.split(".")
    return len(parts) == 4 and all(
        part.isdigit() and 0 <= int(part) <= 255 for part in parts
    )


def _valid_dob(raw: str, context: str) -> bool:
    del context
    for fmt in (
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%d-%m-%y",
        "%d/%m/%y",
        "%d %B %Y",
        "%d %b %Y",
        "%B %d, %Y",
        "%b %d, %Y",
    ):
        try:
            parsed = datetime.strptime(raw.strip(), fmt)
            return 1900 <= parsed.year <= datetime.now().year
        except ValueError:
            continue
    return False


def _valid_upi(raw: str, context: str) -> bool:
    handle = raw.rsplit("@", 1)[-1].casefold()
    return handle in _UPI_HANDLES or _has_any_context(context, _UPI_CONTEXT)


def _valid_phone_context_required(raw: str, context: str) -> bool:
    return _valid_phone(raw, context)


def _valid_personal_url(raw: str, context: str) -> bool:
    lowered = raw.casefold()
    if any(
        domain in lowered
        for domain in (
            "linkedin.com/in/",
            "github.com/",
            "instagram.com/",
            "twitter.com/",
            "x.com/",
        )
    ):
        return True
    return _has_any_context(context, _PERSONAL_URL_CONTEXT)


@dataclass(frozen=True)
class Recognizer:
    entity_type: str
    pattern: re.Pattern[str]
    confidence: float
    group: int = 0
    validator: Callable[[str, str], bool] | None = None
    confidence_fn: Callable[[str, bool], float] | None = None
    context_keywords: tuple[str, ...] = ()
    context_required: bool = False


def _recognizer_entries() -> tuple[Recognizer, ...]:
    return (
        Recognizer(
            "AUTH_SECRET",
            SECRET_PATTERN,
            0.99,
        ),
        Recognizer(
            "AUTH_SECRET",
            _CREDENTIAL_PATTERN,
            0.98,
            group=1,
        ),
        Recognizer(
            "AUTH_SECRET",
            _BEARER_PATTERN,
            0.98,
            group=1,
        ),
        Recognizer("EMAIL_ADDRESS", _EMAIL_PATTERN, 0.96, group=1),
        Recognizer(
            "PHONE_NUMBER",
            _PHONE_PATTERN,
            0.9,
            group=0,
            validator=_valid_phone_context_required,
            confidence_fn=lambda raw, has_context: (
                0.9
                if has_context
                or raw.startswith(("+", "0"))
                or re.search(r"[ -]", raw)
                else 0.78
            ),
            context_keywords=_PHONE_CONTEXT,
        ),
        Recognizer(
            "PHONE_NUMBER",
            _INTERNATIONAL_PHONE_PATTERN,
            0.88,
            group=1,
            validator=_valid_phone,
        ),
        Recognizer(
            "AADHAAR_NUMBER",
            _AADHAAR_PATTERN,
            0.9,
            group=1,
            validator=_valid_aadhaar,
            confidence_fn=_aadhaar_confidence,
            context_keywords=_AADHAAR_CONTEXT,
        ),
        Recognizer(
            "PAN_NUMBER",
            _PAN_PATTERN,
            0.95,
            group=1,
            validator=_valid_pan,
        ),
        Recognizer(
            "PASSPORT_NUMBER",
            _PASSPORT_PATTERN,
            0.88,
            group=1,
            validator=_valid_passport,
            context_keywords=_PASSPORT_CONTEXT,
            context_required=True,
        ),
        Recognizer(
            "INDIAN_PASSPORT_NUMBER",
            _PASSPORT_PATTERN,
            0.92,
            group=1,
            validator=_valid_indian_passport,
            context_keywords=(),
            context_required=False,
        ),
        Recognizer(
            "DRIVING_LICENSE_NUMBER",
            _DL_PATTERN,
            0.9,
            group=1,
            context_keywords=_DL_CONTEXT,
            context_required=True,
        ),
        Recognizer(
            "VOTER_ID",
            _VOTER_PATTERN,
            0.9,
            group=1,
            context_keywords=_VOTER_CONTEXT,
            context_required=True,
        ),
        Recognizer(
            "CREDIT_CARD",
            _CREDIT_CARD_PATTERN,
            0.97,
            group=1,
            validator=_valid_credit_card,
        ),
        Recognizer(
            "BANK_ACCOUNT_NUMBER",
            _BANK_ACCOUNT_PATTERN,
            0.86,
            group=1,
            context_keywords=_BANK_CONTEXT,
            context_required=True,
        ),
        Recognizer(
            "IFSC_CODE",
            _IFSC_PATTERN,
            0.96,
            group=1,
        ),
        Recognizer(
            "UPI_ID",
            _UPI_PATTERN,
            0.9,
            group=1,
            validator=_valid_upi,
            confidence_fn=lambda raw, has_context: (
                0.9
                if has_context
                or raw.rsplit("@", 1)[-1].casefold() in _UPI_HANDLES
                else 0.82
            ),
            context_keywords=_UPI_CONTEXT,
        ),
        Recognizer(
            "FINANCIAL_IDENTIFIERS",
            _FINANCIAL_ID_PATTERN,
            0.85,
            group=1,
            context_keywords=_FINANCIAL_CONTEXT,
            context_required=True,
        ),
        Recognizer(
            "IP_ADDRESS",
            _IPV4_PATTERN,
            0.86,
            group=1,
            validator=_valid_ipv4,
        ),
        Recognizer(
            "DATE_OF_BIRTH",
            _DOB_PATTERN,
            0.9,
            group=1,
            validator=_valid_dob,
        ),
        Recognizer(
            "PERSON",
            _PERSON_TITLE_PATTERN,
            0.85,
            group=1,
        ),
        Recognizer(
            "PERSON",
            _PERSON_LABEL_PATTERN,
            0.82,
            group=1,
        ),
        Recognizer(
            "PERSON",
            _PERSON_MY_NAME_PATTERN,
            0.82,
            group=1,
        ),
        Recognizer(
            "HOME_ADDRESS",
            _HOME_ADDRESS_PATTERN,
            0.82,
            group=1,
        ),
        Recognizer(
            "LOCATION",
            _LOCATION_PATTERN,
            0.78,
            group=1,
        ),
        Recognizer(
            "PERSONAL_CONTACT_DETAILS",
            _CONTACT_PATTERN,
            0.78,
            group=1,
        ),
        Recognizer(
            "USER_IDENTIFIERS",
            _USER_ID_PATTERN,
            0.82,
            group=1,
        ),
        Recognizer(
            "PERSONAL_URL",
            _URL_PATTERN,
            0.8,
            group=1,
            validator=_valid_personal_url,
            context_keywords=_PERSONAL_URL_CONTEXT,
        ),
    )


RECOGNIZERS: tuple[Recognizer, ...] = _recognizer_entries()


def recognize_candidates(
    text: str,
    *,
    strict: bool = False,
) -> list[tuple[str, int, int, float]]:
    """Run all local recognizers and return (entity, start, end, confidence)."""
    candidates: list[tuple[str, int, int, float]] = []
    if not isinstance(text, str) or not text:
        return candidates
    for recognizer in RECOGNIZERS:
        try:
            for match in recognizer.pattern.finditer(text):
                raw = match.group(recognizer.group)
                if raw is None:
                    continue
                start, end = match.span(recognizer.group)
                if start < 0 or end <= start:
                    continue
                window_start = max(0, match.start() - 80)
                window_end = min(len(text), match.end() + 80)
                context_window = text[window_start:window_end]
                has_context = _has_any_context(
                    context_window,
                    recognizer.context_keywords,
                ) if recognizer.context_keywords else False
                if recognizer.context_required and not has_context:
                    continue
                if recognizer.validator is not None and not recognizer.validator(
                    raw,
                    context_window,
                ):
                    continue
                if recognizer.confidence_fn is not None:
                    confidence = recognizer.confidence_fn(raw, has_context)
                elif recognizer.context_keywords and not has_context:
                    confidence = min(recognizer.confidence, 0.78)
                else:
                    confidence = recognizer.confidence
                candidates.append(
                    (recognizer.entity_type, start, end, float(confidence))
                )
        except Exception:
            # A malformed string must not crash the whole pipeline unless a
            # streaming caller requests fail-closed strict inspection.
            if strict:
                raise
            continue
    return candidates
