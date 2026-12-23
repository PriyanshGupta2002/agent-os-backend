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

Run database migrations before starting the API:

```bash
uv run alembic upgrade head
```
