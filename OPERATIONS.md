# AgentOS Controlled-Staging Operations Runbook

This runbook documents the implemented reliability, observability and recovery
behaviour. It does not describe metrics/endpoints that are not implemented.

## 1. Event durability and ordering

### Confirmed guarantees

- Durable protocol events are committed to `outbox_events` before the live
  broker write-through is attempted (`AgentProtocolService._emit_event`).
- A Redis publish failure is logged (`agent.event.live_publish_failed`) and
  does not delete or roll back the committed outbox row.
- Outbox payloads contain a stable `event_id`; live write-through and later
  outbox retries use the same event ID.
- `RedisEventBroker.publish` deduplicates by stable event ID and, when supplied,
  custom dedupe key. Duplicate/late retries return the original event and do
  not append a second Redis stream entry.
- Outbox claims for `aggregate_type='run'` are head-of-line blocked by earlier
  unpublished/non-dead-lettered events for the same run. Later events for that
  run cannot overtake an earlier pending or retrying event; other runs are not
  blocked.
- Normal completion order is: message start -> token/tool/approval events ->
  content-block finish -> message finish -> activity end -> lifecycle completed.

### Controlled outage verification performed

A live test stopped the isolated Redis instance, emitted a durable lifecycle
event through `AgentProtocolService._emit_event`, and verified:

1. The outbox row was committed with `published_at IS NULL`.
2. The live failure was logged as `agent.event.live_publish_failed`.
3. After Redis restarted, the outbox worker delivered the event with the same
   stable event ID and stream sequence `1`.
4. Re-delivering the same outbox snapshot returned the same event ID/sequence
   and left Redis stream length at `1`.
5. A subsequent live event after recovery received sequence `2`.
6. Per-run head-of-line blocking prevented a later run event from being claimed
   while the earlier retry was delayed.

### Important failure boundary

Durable events remain in PostgreSQL and can be replayed after a Redis outage.
Ephemeral token/tool activity events are not persisted in the outbox; if Redis
is unavailable during a run, those live events can be missed. Clients must
reconcile from persisted conversation messages and run state on reconnect.

## 2. Operational visibility inventory

### Implemented log signals

| Signal | Log shape / location |
|---|---|
| Redis live publish failure | `WARNING agent.event.live_publish_failed run_id=<id> error_type=<type>` in `modules/agent_protocol/services.py` |
| Outbox delivery failure | `ERROR outbox.delivery_failed event_id=<id> event_type=<type> attempts=<n> permanent=<bool>` plus exception traceback in `modules/outbox/worker.py` |
| Outbox lease lost | `WARNING outbox.lease_lost_on_publish`, `outbox.lease_lost_on_retry`, or `outbox.lease_lost_on_dead_letter` |
| Outbox worker/cleanup failure | `ERROR outbox.heartbeat_failed`, `outbox.worker_lane_failed`, `outbox.cleanup_failed` |
| Approval event publish failure | `ERROR agent.approval.event_publish_failed approval_id=<id> error_type=<type>` |
| Run failure | `ERROR agent.run.failed run_id=<id> error_type=<type>` |
| Run recovery | `INFO run.recovery_rescheduled`; `ERROR run.recovery_missing_payload` |
| SSE replay gap | Returned to SSE client as `event: error` with JSON `{"error":"replay_gap",...}`; **no server-side log/metric** |
| MCP transport failure | `WARNING MCP transport failure category=<category> error_type=<type>` |
| MCP timeout in tool wrapper | `WARNING MCP request timed out (provider=... tool=... timeout_category=...)` |
| MCP tool error | `ERROR MCP tool '<name>' failed: <redacted error>` |
| Tool guardrail/retry | `guardrail.*`, `tool.retry_scheduled`, `tool.retry_succeeded`, `tool.retry_exhausted`, `tool.retry_stopped` |

### Not implemented (do not assume they exist)

- No Prometheus/OpenTelemetry metrics endpoint or counters.
- No admin/health endpoint reporting outbox pending/dead-letter/retry counts.
- No dedicated `/ready` or `/live` dependency-probe endpoint.
- SSE replay gaps are not logged server-side and have no metric.
- MCP transport failures have logs only, no metric/counter.
- Standard Python logging only; no Sentry/error-reporting backend is configured.
- `/api/health` returns static `{"status":"healthy"}` without probing PostgreSQL
  or Redis.

### SQL queries for outbox monitoring

Run with a read-only PostgreSQL role. Keep credentials out of command logs.

```sql
-- Pending, non-dead-letter count (includes retry-scheduled rows)
SELECT count(*) AS pending_count
FROM outbox_events
WHERE published_at IS NULL AND dead_lettered_at IS NULL;

-- Age of the oldest pending event in seconds
SELECT COALESCE(EXTRACT(EPOCH FROM (now() - min(created_at))), 0) AS oldest_pending_age_seconds
FROM outbox_events
WHERE published_at IS NULL AND dead_lettered_at IS NULL;

-- Rows currently in retry/backoff and total retry attempts (attempts - 1)
SELECT
  count(*) FILTER (WHERE attempts > 1) AS retrying_rows,
  COALESCE(sum(GREATEST(attempts - 1, 0)), 0) AS retry_attempts
FROM outbox_events
WHERE published_at IS NULL AND dead_lettered_at IS NULL;

-- Dead-letter count
SELECT count(*) AS dead_letter_count
FROM outbox_events
WHERE dead_lettered_at IS NOT NULL;

-- Recent failures / dead letters for triage
SELECT id, sequence, dedupe_key, event_type, aggregate_type, aggregate_id,
       attempts, available_at, locked_until, last_error, dead_lettered_at,
       published_at, created_at
FROM outbox_events
WHERE published_at IS NULL
ORDER BY dead_lettered_at DESC NULLS LAST, sequence ASC
LIMIT 100;
```

## 3. Runbook: dead-lettered control events

Control events include `agent.protocol_event`, `run.execute`, `run.resume`, and
`run.cancel`; usage/analytics events are non-control but still may need replay.

1. **Inventory the dead letter**
   - Query the triage SQL above for `dead_lettered_at IS NOT NULL`.
   - Record `id`, `dedupe_key`, `event_type`, `aggregate_id`, `attempts`,
     `last_error`, and payload event ID.
   - Do not paste secrets or raw user data into incident notes; logs/errors are
     redacted by the privacy layer, but payload inspection should follow the
     same handling policy.

2. **Check whether the effect actually happened**
   - `run.execute` / `run.resume`: inspect `runs.status`, `runs.execution_payload`,
     and `tool_approvals.status`.
   - `run.cancel`: check `runs.cancel_requested_at` and `runs.status`.
   - `agent.protocol_event`: check whether the event ID already exists in the
     Redis stream for the run
     (`agentos:thread:{<thread_id>}:run:{<run_id>}:events`) using
     `XRANGE`/`XREVRANGE`, and compare with persisted run/message state.

3. **Choose recovery**
   - **Transient dependency recovered** (Redis was down, now healthy): reset the
     row for retry only after checking the effect is not already complete.
     Use a transaction and the exact row ID/dedupe key:

     ```sql
     BEGIN;
     SELECT id, dedupe_key, event_type, aggregate_id, attempts, dead_lettered_at
     FROM outbox_events
     WHERE id = '<dead_letter_id>' AND dedupe_key = '<dedupe_key>'
     FOR UPDATE;

     UPDATE outbox_events
     SET dead_lettered_at = NULL,
         attempts = 0,
         available_at = now(),
         locked_until = NULL,
         lock_token = NULL,
         last_error = NULL,
         updated_at = now()
     WHERE id = '<dead_letter_id>'
       AND dedupe_key = '<dedupe_key>'
       AND dead_lettered_at IS NOT NULL;
     COMMIT;
     ```

     The worker will reclaim the row. Redis event-ID deduplication prevents a
     duplicate stream append when the original event was already published.
   - **Redis/data is still unavailable:** do not reset in a loop. Keep the row
     dead-lettered, restore Redis/DB first, then re-evaluate.
   - **Effect already happened but event notification is missing:** prefer
     reconciling clients from persisted messages/run status instead of replaying
     a stale terminal event. If a notification replay is still required, inspect
     the run state first and note that a non-terminal `run.resume` must never be
     replayed for a run that is already completed/failed/cancelled.
   - **Control event remains permanently invalid:** leave it dead-lettered for
     audit, fix the underlying run/approval state, and do not delete the row
     until the incident review completes.

4. **Verify recovery**
   - Wait for the outbox worker poll/exponential retry window.
   - Re-run the triage query: row must have `published_at IS NOT NULL`,
     `dead_lettered_at IS NULL`, `last_error IS NULL`, and no stale lock.
   - Confirm the run/message state and, for protocol events, the Redis stream
     sequence/event ID.
   - Check `outbox.delivery_failed` stops recurring.

5. **Dead-letter retention**
   - Dead letters are retained by `OUTBOX_DEAD_LETTER_RETENTION_DAYS` (default
     30 days) and are removed by the cleanup loop. Export/record incident
     context before retention expires.

## 4. Runbook: SSE replay gaps

1. **Symptoms**
   - SSE endpoint emits:
     `event: error` followed by
     `data: {"error":"replay_gap","message":"Replay gap detected..."}`.
   - Client may also fail to parse/continue if it reconnects with a cursor that is
     older than the earliest retained Redis stream entry.

2. **Causes**
   - Redis stream trimmed by `REDIS_STREAM_MAXLEN` (default 10,000 entries).
   - Stream TTL expired (`REDIS_STREAM_TTL_SECONDS`, default 7 days).
   - Redis eviction, flush, manual deletion, or a missing stream entry.
   - Client reconnected with a stale `since` cursor after stream retention moved.

3. **Immediate recovery**
   - Stop relying on the lost SSE suffix; fetch persisted conversation messages
     and run status from the API to reconcile the UI.
   - For a still-active run, re-read the error's `earliest_available` value if
     available in the error/log context, then reconnect with
     `since=<earliest_available - 1>` only if the missing suffix is acceptable
     and the run is non-terminal. A `since=0` reconnect does not bypass a gap
     when the earliest retained sequence is greater than 1.
   - For a terminal run (`completed`, `failed`, `interrupted`), load the final
     persisted message/run state instead of waiting for a replayed terminal
     event.
   - If Redis was restarted/evicted and the run is still active, the live
     process may still complete; reconcile via HTTP and require a fresh stream
     only for subsequent runs if the active stream is unrecoverable.

4. **Inspection commands**

   ```bash
   # Key names use Redis hash tags around thread_id
   redis-cli -u "$REDIS_URL" XLEN 'agentos:thread:{<thread_id>}:run:{<run_id>}:events'
   redis-cli -u "$REDIS_URL" XRANGE 'agentos:thread:{<thread_id>}:run:{<run_id>}:events' - + COUNT 1
   redis-cli -u "$REDIS_URL" XINFO STREAM 'agentos:thread:{<thread_id>}:run:{<run_id>}:events'
   redis-cli -u "$REDIS_URL" TTL 'agentos:thread:{<thread_id>}:run:{<run_id>}:events'
   ```

   Check Redis maxmemory policy/eviction and any stream trim/TTL configuration.

5. **Follow-up**
   - Increase retention only with capacity planning; do not silently raise limits
     in production without sizing Redis memory.
   - Add centralized log ingestion for the SSE error path if needed; the current
     server does not log or meter `ReplayGapError`.

## 5. Staging configuration checklist

### Required backend environment

These are required by `Settings` or by startup/runtime behavior:

- `DATABASE_URL` — PostgreSQL async URL.
- `LANGGRAPH_DATABASE_URL` — PostgreSQL URL used by LangGraph checkpointer/store.
- `SECRET_KEY` — JWT signing key (use a strong random value).
- `INTEGRATION_ENCRYPTION_KEY` — valid Fernet key for OAuth/credential
  encryption; generate with the `cryptography` Fernet utility. The
  `.env.example` placeholder is not a valid key.
- `REDIS_URL` — required operationally; `src/main.py` refuses to start without
  it even though the settings field is typed optional.
- `OPENROUTER_API_KEY` — required for model calls; read by the ChatOpenRouter
  client rather than validated by `Settings`.
- `ALGORITHM` (default `HS256`), token lifetimes and tuning values may use
  defaults, but set explicitly for staging review.

### Optional/feature-specific backend environment

- `DATABASE_SSL=true` when required by staging PostgreSQL.
- `TAVILY_API_KEY` — needed for web search agent tools.
- `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`, `GITHUB_OAUTH_CALLBACK_URL` —
  needed for GitHub OAuth/MCP integration.
- `EVAL_LLM_ENABLED`, `EVAL_JUDGE_MODEL`, `EVAL_TRACING`,
  `DEEPEVAL_TELEMETRY_OPT_OUT` — evaluation only; keep LLM judges disabled in
  normal staging runtime unless explicitly running the eval job.
- `TEST_DATABASE_URL`, `TEST_REDIS_URL`, `RUN_MCP_INTEGRATION` — test-only; never
  use production credentials or shared production DB/Redis for tests.

### Frontend environment

- `NEXT_PUBLIC_API_URL`
- `BACKEND_API_URL`

### Security/configuration findings

- `src/main.py` CORS allows only `http://localhost:3000`. A staging frontend on
  a non-local origin will be blocked unless this configuration is updated
  before staging deployment.
- MCP URL validation requires HTTPS, no embedded credentials, standard port 443,
  and public/global IP resolution. Private/loopback HTTP MCP servers are
  rejected; only the integration-test harness overrides this for local tests.
- `.env` is ignored by git and `.env.example` contains placeholders only.
  Do not print or copy secret values into reports/logs.
- Log redaction is installed at startup (`install_log_redaction_filter`) and
  privacy diagnostics emit entity metadata without raw values. Integration
  credentials/OAuth tokens are encrypted with Fernet.
- No centralized error reporting backend (for example Sentry) is configured;
  staging must collect/redact application logs centrally.

### Database migration and connectivity verification

- Test PostgreSQL connectivity verified through the test suites and
  `alembic current`.
- Migration heads: `002_seed_usage_pricing` (`alembic heads`).
- Test database current revision: `002_seed_usage_pricing` (`alembic current`).
- **Important drift finding:** `alembic check` fails against the test schema.
  It reports metadata drift including model-pricing/usage/feedback/exchange-rate
  tables not present in Alembic model metadata imports, and a
  `tool_approvals` unique-constraint vs unique-index difference. `upgrade head`
  is applied, but autogenerate/drift checking is not clean; fix migration
  metadata/imports before relying on drift checks in staging CI.

### Redis and MCP connectivity verification

- Isolated local Redis connectivity verified (startup, publish/subscribe,
  reconnect, outage/recovery).
- Real MCP protocol connectivity verified against the controlled local
  streamable-HTTP server (handshake, discovery, invocation, failures, timeout,
  retry/non-retry, reconnect).
- Staging Redis endpoint, staging PostgreSQL endpoint, and external production
  MCP credentials were not available for verification and were not contacted.

### Health/readiness limitation

- Only `GET /api/health` exists and returns static healthy; it does not check
  PostgreSQL, Redis, outbox worker, or MCP connectivity. Add deployment probes
  or an external dependency check before relying on it for staging rollout.
