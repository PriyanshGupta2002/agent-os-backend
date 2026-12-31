uv run uvicorn main:app --reload --app-dir src  
## Reliability: Idempotency and Transactional Outbox

Mutation endpoints accept an `Idempotency-Key` header (maximum 255 characters).
A request is bound to its authenticated user, HTTP method/path scope, and canonical
request payload:

- The key must be a non-empty string of at most 255 characters.
- Reusing a key with a different payload returns `409 Conflict`.
- Concurrent requests for the same key and payload wait for the in-progress
  transaction within a bounded database lock timeout, then replay the stored
  response or return `409 Conflict` with `Retry-After`.
- Completed responses are retained for the configured idempotency TTL (24 hours
  by default), subject to periodic cleanup.

Keyed mutation handlers perform domain writes, idempotency completion, response
snapshotting, and outbox enqueueing in one PostgreSQL transaction. A durable
outbox worker claims rows with `FOR UPDATE SKIP LOCKED`, renews leases with
heartbeats, retries failed deliveries with exponential backoff, and removes old
published rows. Protocol stream events use stable event IDs plus Redis-side
deduplication so retried deliveries do not create duplicate stream entries.

**Delivery guarantee:** HTTP idempotency and the outbox provide at-least-once
delivery with deduplication for internally controlled effects. They do **not**
guarantee exactly-once execution of external MCP tool side effects. A crash or
ambiguous network failure around an external tool call can cause the tool to be
invoked again on retry, so write tools must use their provider's own idempotency
or reconciliation mechanisms where available.

**SSE ordering:** durable protocol events are still committed to the outbox,
but are also written through to the event broker immediately so token, tool,
approval and lifecycle events stay in logical order. Outbox retries use the same
stable event ID and are deduplicated by the Redis broker. Per-run outbox claims
block later events until an earlier unsettled event is published, preventing a
terminal or approval result from overtaking its predecessor during retries.

Run database migrations before starting the API:

```bash
uv run alembic upgrade head
```

## Privacy: PII Detection, Redaction and Guardrails

AgentOS includes a centralized local privacy layer under `src/modules/privacy/`.
All PII detection, risk classification, policy decisions and redaction go through
this module; feature code does not define independent PII regexes.

### What the layer protects

- Incoming user messages are inspected and logged only as sanitized metadata
  (entity type, risk, action, source, count). Original user input is preserved
  for authorized tasks.
- Outbound LLM requests (including summarization prompts and fallback model
  calls) are scanned before they leave the process. Sensitive identifiers are
  replaced with redaction labels or per-call placeholders. Credentials are never
  sent to an external model.
- MCP tool arguments are scanned before execution. High-risk or disallowed
  personal data is blocked; WRITE tools remain behind the existing human-in-the-
  loop approval flow and are never automatically retried.
- MCP tool results are scanned before entering model context and remain wrapped
  in the existing `<untrusted_data>` delimiter.
- Final assistant responses are checked before persistence and streaming
  emission. Responses mask contact and identity/financial/government identifiers
  by default; an explicitly configured purpose-bound exception can allow a
  bounded entity set.
- Long-term memory writes and retrieval are screened as described below.
- Diagnostic logs, tool errors, retry logs and outbox failure strings are
  sanitized. Structured `pii_detected` metadata is emitted without raw values.

### Supported entity categories

- Contact: `EMAIL_ADDRESS`, `PHONE_NUMBER`, `PERSONAL_CONTACT_DETAILS`
- Personal identity: `PERSON`, `DATE_OF_BIRTH`, `HOME_ADDRESS`, `LOCATION`,
  `PASSPORT_NUMBER`, `INDIAN_PASSPORT_NUMBER`
- Indian identifiers: `AADHAAR_NUMBER`, `PAN_NUMBER`,
  `DRIVING_LICENSE_NUMBER`, `VOTER_ID`
- Financial: `CREDIT_CARD`, `BANK_ACCOUNT_NUMBER`, `IFSC_CODE`, `UPI_ID`,
  `FINANCIAL_IDENTIFIERS`
- Digital: `IP_ADDRESS`, `PERSONAL_URL`, `USER_IDENTIFIERS`
- Credentials: `AUTH_SECRET` (existing AgentOS secret formats, bearer tokens,
  labeled passwords/API keys/tokens)

### Indian-specific recognizers and validation

- Aadhaar: 12 digits with optional 4-4-4 formatting, Verhoeff checksum and
  Aadhaar/UIDAI context validation. Arbitrary unformatted 12-digit numbers
  without context are not classified as Aadhaar.
- PAN: `[A-Z]{5}[0-9]{4}[A-Z]` with valid entity-type character validation.
- Indian passport: one letter + seven digits with passport and India context.
- Driving licence and voter ID: context-required formats to avoid false
  positives.
- IFSC: `[A-Z]{4}0[A-Z0-9]{6}`.
- UPI ID: known UPI handles or explicit UPI/VPA context; generic email domains
  are not classified as UPI.
- Phone: Indian mobile validation with optional `+91`/`0` prefix, separators,
  or phone/mobile context.
- Credit cards require Luhn validation; bank accounts require bank/account
  context.
- Common English and Hinglish/Devanagari context keywords are supported
  (for example `फोन`, `मोबाइल`, `आधार`, `पता`, `नाम`, `पासपोर्ट`, `खाता`,
  `मतदाता`).

### Detector dependency decision (Presidio evaluation)

Microsoft Presidio (`presidio-analyzer` / `presidio-anonymizer`) was evaluated.
Presidio 2.2.366 declares Python `>=3.11,<3.15`, so it is syntax-compatible with
this Python 3.13 backend, and the project already has the required
`pydantic>=2.12.5`. However, it adds a large dependency footprint (`spacy`,
`numpy`, `phonenumbers`, `tldextract`) and still requires downloading a separate
local spaCy model. To keep deployment self-contained, deterministic and offline-
friendly, AgentOS uses custom local recognizers with checksum/context validation
and no external PII API. The recognizer registry is structured so a Presidio
adapter can be added later without scattering regexes.

### Privacy policies and actions

`PIIPolicyEngine` classifies detections as:

- `ALLOW`: normal non-sensitive context, authorized purpose-bound exceptions, or
  low-risk identifiers where appropriate.
- `REDACT`: external LLM requests/responses, logs, tool results, retrieved
  memory, approval display, and default policy.
- `BLOCK`: high-risk identifiers to tools/public search, credentials in tool
  arguments, and forbidden memory writes.
- `REQUIRE_APPROVAL`: contact PII sent to a non-public MCP tool unless an
  authorized/approved workflow explicitly permits it, and high-risk external
  share/export operations without approval.

Risk levels are `low` (e.g., IP), `medium` (contact details), `high` (home
address, identity, financial identifiers) and `critical` (government IDs,
payment credentials, secrets). Risk levels can be overridden programmatically
through `PIIPolicyEngine(risk_overrides=...)`.

### External LLM redaction behavior

The `PIIModelGuardMiddleware` runs inside `ToolRetryMiddleware`/summarization
composition and redacts model request system messages, conversation messages
and tool-call arguments before the external model provider sees them. Redaction
uses per-call placeholders such as `[EMAIL_ADDRESS_1]`; the placeholder-to-raw
mapping exists only in local memory for that single model invocation and is not
persisted or shared. Low-risk identifiers can pass; medium/high/critical
identifiers are redacted unless an explicit `authorized_purpose` and
`authorized_entities` binding is configured. Secrets are always redacted.
Summarization prompts are protected with the same policy before the summarizer
model is called.

### MCP tool protection

- `ToolGuardrail` scans nested tool arguments. Public search tools (Tavily)
  cannot receive high-risk identifiers and cannot receive contact PII via
  argument blocking. Other MCP tools block high-risk identifiers; contact PII
  requires approval/authorization. Existing READ/WRITE/DENIED classification,
  HITL approval, and the overall 45-second timeout are preserved.
- Tool retries remain bounded and READ-only; PII checks do not retry writes.
- Tool results are redacted through the tool-result policy, existing secrets are
  removed, and output stays inside `<untrusted_data>` delimiters.

### Long-term memory protection

- Automatic extraction refuses Aadhaar/PAN/passport/government IDs, credit
  cards, bank/financial identifiers, home addresses, credentials and secrets.
- Contact details require consent and secure storage support, which is
  intentionally rejected by default (`remember` returns `None` and extraction
  returns no record; a rejected write is never reported as saved).
  Application-level encryption for opt-in contact memories was evaluated, but
  plaintext contact memory writes are rejected until an encrypted secure-storage
  path is enabled.
- Explicit `remember` instructions are screened separately; a non-contact
  profile fact (such as a name) can be explicitly stored, while forbidden and
  contact identifiers remain blocked.
- Retrieved memories are re-filtered before prompt injection, so legacy stored
  PII is redacted instead of being injected into model context. User namespace
  isolation is unchanged.

### Configuration

Add these settings to `.env` (defaults shown):

```dotenv
PII_GUARDRAILS_ENABLED=true
PII_LOCAL_DETECTION=true
PII_LOG_REDACTION_ENABLED=true
PII_EXTERNAL_LLM_REDACTION=true
PII_MEMORY_PROTECTION=true
PII_MIN_CONFIDENCE=0.75
PII_DEFAULT_ACTION=redact
PII_TOOL_PROTECTION_ENABLED=true
PII_RESPONSE_REDACTION_ENABLED=true
```

Set `PII_GUARDRAILS_ENABLED=false` only for a controlled debugging environment;
setting an invalid `PII_DEFAULT_ACTION` falls back to `redact`.

### Known limitations

Detection is not 100% accurate. Free-form names, addresses, locations and
personal URLs rely on labels/titles or context and may miss unlabelled or
paraphrased mentions. Indian regional-language detection beyond common Hinglish
and Devanagari context keywords is limited. Streaming tokens are redacted per
chunk and the completed assistant message is checked again; an identifier split
across chunk boundaries can still appear transiently in streamed text before the
final response check. PII detection does not replace authentication,
authorization, access control or secret management. Presidio's NLP models are
not bundled, so recognition of names and addresses is deterministic rather than
statistical.

### Adding custom recognizers

Add a `Recognizer` entry in `src/modules/privacy/recognizers.py` with an
`entity_type`, compiled regex, confidence, optional validator/confidence
function, and optional context keywords. Add the entity's risk level in
`src/modules/privacy/schemas.py` (`ENTITY_RISK`), and add policy rules in
`src/modules/privacy/policy.py` if the default policy is not appropriate. Keep
raw values out of logs and add synthetic tests under `tests/test_pii_*.py`.

## Evaluations (DeepEval)

The backend includes an offline deterministic eval suite and an opt-in
LLM-judged DeepEval baseline under `evals/`. Deterministic evals run the real
AgentOS LangGraph graph and protocol service with scripted provider/MCP
boundaries and synthetic data. LLM judges are kept outside the normal CI gate
and require explicit environment enablement; no Confident AI key is required and
DeepEval telemetry is disabled by default. See `evals/README.md` for the
scenario matrix, commands, metrics and known gaps, and
`evals/reports/baseline.md` for the recorded baseline.

Opt-in integration tests for real Redis and a local streamable-HTTP MCP server
live under `tests/integration/` and are skipped unless explicitly enabled. See
`tests/integration/README.md` for isolated commands and coverage.

Operational monitoring, dead-letter/replay-gap runbooks, staging environment
requirements and migration/connectivity checks are documented in
`OPERATIONS.md`.
