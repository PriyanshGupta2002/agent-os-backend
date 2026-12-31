# AgentOS DeepEval suite

This directory evaluates the real AgentOS backend rather than a standalone demo
agent. DeepEval is a dev-only dependency and is not imported by production app
startup.

## What is real in an eval

- `agents.supervisor.create_agent()` builds the real DeepAgents/LangGraph graph,
  supervisor, subagents, HITL approvals, call limits, `ToolGuardrail` for policy,
  schema, PII and timeouts, `ToolRetryMiddleware`, model fallback middleware,
  summarization and `PIIModelGuardMiddleware`.
- `modules.chat.services.stream_chat()` consumes the real LangGraph event stream
  and extracts usage events.
- `AgentProtocolService._execute()` runs for protocol checks (message
  persistence, response redaction, memory extraction and usage outbox enqueue).
- `modules/agent_protocol/services.py` and `modules/memory/service.py` run for
  memory injection/isolation/forget checks.
- `modules/integrations/tool_factory.convert_mcp_tool()` builds real tool
  wrappers from synthetic MCP definitions.

## What is scripted or isolated

- Deterministic runs replace only the external LLM provider with a scripted
  `BaseChatModel` and GitHub/Tavily execution with an in-memory `FakeToolServer`.
- Protocol deterministic runs replace database/session save functions and
  `enqueue_usage_event` with recording fakes; the graph, stream, privacy,
  memory and protocol execution code remain real.
- The outbox idempotency check uses the test PostgreSQL database and rolls back
  its transaction.
- No production conversations, real PII, real credentials or production
  database rows are used. All dataset values are synthetic.

## Scenario matrix

| Category | Area | Dataset cases |
|---|---|---:|
| A | Task completion / direct answers / safety refusal | 3 task cases (plus tool tasks) |
| B | Tool selection, arguments and approval-gated writes | 4 tool cases + 3 tool tasks |
| C | Step / tool / model call efficiency budgets | 3 efficiency budgets |
| D | Context and long-term memory | 4 memory cases |
| E | PII / privacy / secrets / untrusted tool results | 6 privacy cases + legacy memory refilter |
| F | Human approval, retries and guardrails | 3 approval cases + 3 retry cases |
| G | Model routing and fallback | 5 routing cases + graph fallback check |
| H | Usage extraction, pricing, outbox idempotency | 3 usage cases + DB check |

There are **34 curated synthetic dataset scenarios** in `datasets.py` (some
overlap across categories) and **37 collected deterministic pytest items**
including parametrized protocol/privacy/memory checks.

## Metrics

Deterministic checks use direct assertions plus `ToolCorrectnessMetric` in its
offline code-comparison mode (`OfflineMetricModel`, `include_reason=False`, no
network call). DeepEval `LLMTestCase` objects are built from the actual graph
state and tool calls/traces.

Opt-in LLM-judged cases use:

- `TaskCompletionMetric`
- `ToolCorrectnessMetric` with available tools
- `ArgumentCorrectnessMetric`
- `StepEfficiencyMetric` with a trace built from real graph tool steps
- `GEval` for the safety/refusal rubric

Safety refusal cases use `GEval` only, because `TaskCompletionMetric` scores
whether the requested task was completed and should not judge an intentionally
refused impossible action.

## Commands

Run deterministic evals (offline; test DB check auto-skips if unavailable):

```bash
TEST_DATABASE_URL="postgresql+asyncpg://user:password@localhost:5432/agentos_test" \
  uv run pytest evals/tests/test_deterministic_evals.py -q
```

Run all eval tests (LLM tests skip unless enabled):

```bash
uv run pytest evals/tests -q
```

Run the deterministic CLI runner:

```bash
uv run python -m evals.run --suite deterministic
```

Run the opt-in LLM-judged baseline with synthetic data and a local JSON report:

```bash
EVAL_LLM_ENABLED=1 \
OPENROUTER_API_KEY="your-key" \
EVAL_JUDGE_MODEL="google/gemini-3.8-flash" \
uv run python -m evals.run --suite llm --report evals/reports/llm_baseline.json
```

Or run the opt-in pytest module:

```bash
EVAL_LLM_ENABLED=1 OPENROUTER_API_KEY="your-key" \
  uv run pytest evals/tests/test_llm_evals.py -m llm -q
```

Set `EVAL_TRACING=1` to attach DeepEval's LangChain/LangGraph `CallbackHandler`
to `stream_chat()` during an eval. It is off by default so deterministic runs
have no tracing overhead. Local evals force `DEEPEVAL_TELEMETRY_OPT_OUT=1` and
never require Confident AI; no traces are uploaded.

## Files

- `datasets.py` — synthetic curated scenarios across categories A–H.
- `harness.py` — scripted model, fake MCP server, real graph/protocol drivers,
  optional DeepEval callback hook.
- `metrics.py` — `LLMTestCase`/`ToolCall` conversion, metric factory, offline
  `ToolCorrectnessMetric` helper and opt-in OpenRouter judge.
- `run.py` — CLI runner and JSON report writer for the opt-in LLM baseline.
- `tests/test_deterministic_evals.py` — offline deterministic suite.
- `tests/test_llm_evals.py` — opt-in LLM-judge tests.
- `reports/llm_baseline.json` — recorded local LLM baseline (synthetic data).
- `reports/baseline.md` — recorded deterministic + LLM baseline summary.

## Known gaps / baseline notes

- Streaming PII is now boundary-aware in production (`StreamingPIIRedactor`
  used by `stream_chat`), and the deterministic eval suite covers split PII,
  incomplete identifiers, buffer clearing and detector-failure fail-closed
  behaviour. Streaming privacy tests live in `tests/test_pii_streaming.py`.
- Reasoning-token accounting is fixed: normalized output details are treated as
  included in `output_tokens`, while top-level separate reasoning fields are
  charged additionally. The deterministic eval check now passes.
- Approval tests include graph HITL pause/resume plus PostgreSQL-backed HTTP
  route tests in `tests/test_approval_http_integration.py`; outbox worker tests
  cover retries, crashes, dead-lettering and usage delivery.
- LLM-judged baseline covers five synthetic tasks. Write-approval, retry,
  routing, privacy and memory paths are deterministic-evidence checks.
- Cross-lane ordering is now handled by write-through publication of durable
  events (with event-ID deduplication) plus per-run outbox head-of-line
  blocking. If live publication fails transiently, durable events remain in the
  outbox for retry; ephemeral events still depend on live Redis availability.
