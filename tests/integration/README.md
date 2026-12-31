# Opt-in integration tests

These tests use real local infrastructure/protocols and are separate from the
normal unit test run. They are skipped unless their explicit environment flags
are set.

## Real Redis integration tests

Use an isolated disposable Redis instance, never a production Redis or shared
database:

```bash
TMP_REDIS_DIR=/tmp/agentos-redis-it
rm -rf "$TMP_REDIS_DIR" && mkdir -p "$TMP_REDIS_DIR"

redis-server \
  --port 6390 \
  --bind 127.0.0.1 \
  --save "" \
  --appendonly no \
  --dir "$TMP_REDIS_DIR" \
  --daemonize yes \
  --pidfile "$TMP_REDIS_DIR/redis.pid"

TEST_REDIS_URL="redis://127.0.0.1:6390/15" \
  uv run pytest tests/integration/test_redis_integration.py -m redis_integration -q

redis-cli -p 6390 shutdown nosave
```

Covered: publish/subscribe, serialization, multiple subscribers, reconnect with
`since` cursor, temporary unavailability/recovery, duplicate and delayed
delivery with event-ID deduplication, consumer close/cancel cleanup.

## Real MCP protocol integration tests

The test starts a controlled local streamable-HTTP MCP server on
`127.0.0.1` with a random port and uses the real MCP client/transport/session
and `convert_mcp_tool`/retry middleware. No external MCP service is called.

```bash
RUN_MCP_INTEGRATION=1 \
  uv run pytest tests/integration/test_mcp_integration.py -m mcp_integration -q
```

Covered: initialization handshake, tool discovery, invocation, argument
validation, execution failure, network timeout, connection interruption and
reconnect, read-only retry after timeout, WRITE non-retry, cleanup.

## Normal unit suite

To run only the regular suite without collecting opt-in integration tests:

```bash
uv run pytest tests --ignore=tests/integration -q
```
