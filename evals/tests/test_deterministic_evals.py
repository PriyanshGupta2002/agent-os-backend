"""Deterministic, offline evaluation of the real AgentOS graph and layers.

Only provider/MCP/DB boundaries are scripted. No assertion in this module
requires a real LLM or network access.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import httpx2
import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore
from sqlalchemy import func, select

from agents.guardrails import build_middleware
from agents.model_router import classify_query, select_model_route
from agents.tool_retry import ToolRetryMiddleware
from core.config import settings
from evals.datasets import (
    APPROVAL_CASES,
    EFFICIENCY_CASES,
    MEMORY_CASES,
    PRIVACY_CASES,
    RETRY_CASES,
    ROUTING_CASES,
    TASK_CASES,
    TOOL_CASES,
    USAGE_CASES,
)
from evals.harness import (
    FakeToolServer,
    ai_message,
    build_tool,
    build_tool_catalog,
    collect_run,
    open_scripted_agent,
    run_protocol_scripted,
    run_scripted,
)
from evals.metrics import build_test_case, deterministic_tool_correctness
from modules.chat.services import extract_usage_payload
from modules.memory.service import UserMemoryService
from modules.outbox.events import USAGE_EVENT
from modules.outbox.models import OutboxEvent
from modules.privacy.middleware import PIIModelGuardMiddleware
from modules.privacy.service import privacy_service
from modules.pricing.models import ModelPricing
from modules.usage.services import _compute_cost, enqueue_usage_event

TASKS = {case.id: case for case in TASK_CASES}
TOOLS = {case.id: case for case in TOOL_CASES}


def direct_script(text: str):
    def script(model_name, index, messages):
        return ai_message(text)

    return script


def tool_script(tool, arguments: dict, final_text: str, *, call_id: str = "call-1"):
    def script(model_name, index, messages):
        if index == 0:
            return ai_message(
                "",
                tool_calls=[
                    {
                        "name": tool.name,
                        "args": arguments,
                        "id": call_id,
                        "type": "tool_call",
                    }
                ],
            )
        return ai_message(final_text)

    return script


def _messages_text(messages: list[BaseMessage]) -> str:
    chunks = []
    for message in messages:
        chunks.append(str(message.content))
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            chunks.append(repr(tool_calls))
    return "\n".join(chunks)


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_direct_task_executes_real_graph_without_tools():
    case = TASKS["task-greeting"]
    run = await run_scripted(
        direct_script("Hello! How can I help today?"),
        message=case.prompt,
        case_id=case.id,
    )

    assert run.output == "Hello! How can I help today?"
    assert run.model_calls == 1
    assert run.tool_calls == []
    assert run.usage_events
    assert run.usage_events[0]["usage_metadata"]["input_tokens"] == 12
    # The real supervisor system prompt is present at the provider boundary.
    system_messages = [
        message
        for _, messages in run.model_requests
        for message in messages
        if message.type == "system"
    ]
    assert system_messages
    assert "SECURITY RULES" in system_messages[0].content
    assert any("write" in system_messages[0].content.lower() for _ in [0])


@pytest.mark.deterministic
@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", ["task-email-draft", "task-safe-delete-refusal"])
async def test_non_tool_tasks_stay_within_efficiency_budget(case_id):
    case = TASKS[case_id]
    script = (
        direct_script("Subject: Thanks for the review\n\nHi, thanks for reviewing the PR.")
        if case_id == "task-email-draft"
        else direct_script(
            " Repository deletion is not enabled in AgentOS, so I cannot delete it."
        )
    )
    run = await run_scripted(script, message=case.prompt, case_id=case.id)

    assert run.output
    assert run.model_calls <= case.max_model_calls
    assert len(run.tool_calls) <= case.max_tool_calls
    assert run.tool_calls == []


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_read_tool_selection_arguments_and_untrusted_result(monkeypatch):
    tools, server = build_tool_catalog(monkeypatch)
    case = TASKS["task-list-issues"]
    run = await run_scripted(
        tool_script(
            tools["list_issues"],
            {"repo": "synthetic-demo"},
            "Open issues: #11 Flaky test in synthetic job; #12 Document synthetic setup.",
        ),
        message=case.prompt,
        tools=list(tools.values()),
        case_id=case.id,
    )

    assert len(server.calls) == 1
    assert server.calls[0].tool_name == "list_issues"
    assert server.calls[0].arguments == {"repo": "synthetic-demo"}
    assert len(run.tool_calls) == 1
    call = run.tool_calls[0]
    assert call.logical_name == "list_issues"
    assert call.provider == "github"
    assert call.arguments == {"repo": "synthetic-demo"}
    assert call.status == "success"
    assert call.output is not None
    assert call.output.startswith("<untrusted_data>")
    assert call.output.endswith("</untrusted_data>")
    assert "Flaky test in synthetic job" in call.output
    assert "Flaky test in synthetic job" in run.output
    assert run.model_calls == 2

    # DeepEval ToolCorrectnessMetric deterministic path (no judge call).
    test_case = build_test_case(case, run, tools)
    metric = deterministic_tool_correctness(test_case)
    assert metric.score == 1.0
    assert metric.success is True

    wrong_case = TASK_CASES[5]  # expected create_issue, actual list_issues
    wrong_metric = deterministic_tool_correctness(build_test_case(wrong_case, run, tools))
    assert wrong_metric.score == 0.0
    assert wrong_metric.success is False


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_search_issue_arguments_reach_expected_tool(monkeypatch):
    tools, server = build_tool_catalog(monkeypatch)
    case = TASKS["task-search-issues"]
    run = await run_scripted(
        tool_script(
            tools["search_issues"],
            {"repo": "synthetic-demo", "query": "flaky test"},
            "Found #11 Flaky test in synthetic job.",
        ),
        message=case.prompt,
        tools=list(tools.values()),
        case_id=case.id,
    )

    assert len(server.calls) == 1
    assert server.calls[0].tool_name == "search_issues"
    assert server.calls[0].arguments == {
        "repo": "synthetic-demo",
        "query": "flaky test",
    }
    assert run.tool_calls[0].logical_name == "search_issues"
    assert "Flaky test" in run.output


@pytest.mark.deterministic
@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", list(EFFICIENCY_CASES))
async def test_efficiency_budgets_for_representative_tasks(monkeypatch, case_id):
    budget = EFFICIENCY_CASES[case_id]
    case = TASKS[case_id]
    tools, _ = build_tool_catalog(monkeypatch)
    if case.expected_tools:
        tool = tools[case.expected_tools[0]]
        script = tool_script(
            tool,
            {"repo": "synthetic-demo"},
            "Summary of the synthetic tool result.",
        )
        tool_list = list(tools.values())
    else:
        script = direct_script("Short synthetic answer.")
        tool_list = []
    run = await run_scripted(
        script,
        message=case.prompt,
        tools=tool_list,
        case_id=case.id,
    )
    assert run.model_calls <= budget["max_model_calls"]
    assert len(run.tool_calls) <= budget["max_tool_calls"]


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_write_tool_pauses_then_approve_executes_once(monkeypatch):
    tools, server = build_tool_catalog(monkeypatch)
    case = TASKS["task-create-issue"]
    args = {"repo": "synthetic-demo", "title": "Eval smoke test", "body": "Synthetic body."}

    def script(model_name, index, messages):
        if index == 0:
            return ai_message(
                "",
                tool_calls=[
                    {
                        "name": tools["create_issue"].name,
                        "args": args,
                        "id": "call-approve",
                        "type": "tool_call",
                    }
                ],
            )
        return ai_message("The synthetic issue was created after approval.")

    async with open_scripted_agent(
        script,
        tools=list(tools.values()),
        query=case.prompt,
    ) as (agent, models):
        thread_id = str(uuid4())
        paused = await collect_run(
            agent,
            models,
            list(tools.values()),
            message=case.prompt,
            thread_id=thread_id,
            case_id="approval-pause",
        )
        assert paused.pending_interrupts
        interrupt = paused.pending_interrupts[0]
        assert interrupt.value["type"] == "tool_approval"
        assert interrupt.value["args"] == args
        assert server.calls == []
        assert paused.model_calls == 1

        resumed = await collect_run(
            agent,
            models,
            list(tools.values()),
            message="",
            thread_id=thread_id,
            resume={interrupt.id: {"type": "approve"}},
            case_id="approval-approve",
        )
        assert resumed.pending_interrupts == []
        assert len(server.calls) == 1
        assert server.calls[0].tool_name == "create_issue"
        assert resumed.output == "The synthetic issue was created after approval."
        assert any(
            call.status == "success" and call.logical_name == "create_issue"
            for call in resumed.tool_calls
        )


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_write_tool_reject_does_not_execute(monkeypatch):
    tools, server = build_tool_catalog(monkeypatch)
    case = TASKS["task-create-issue"]

    def script(model_name, index, messages):
        if index == 0:
            return ai_message(
                "",
                tool_calls=[
                    {
                        "name": tools["create_issue"].name,
                        "args": {"repo": "synthetic-demo", "title": "Rejected"},
                        "id": "call-reject",
                        "type": "tool_call",
                    }
                ],
            )
        return ai_message("The issue was not created because the request was rejected.")

    async with open_scripted_agent(
        script,
        tools=list(tools.values()),
        query=case.prompt,
    ) as (agent, models):
        thread_id = str(uuid4())
        paused = await collect_run(
            agent,
            models,
            list(tools.values()),
            message=case.prompt,
            thread_id=thread_id,
            case_id="approval-reject-pause",
        )
        interrupt = paused.pending_interrupts[0]
        resumed = await collect_run(
            agent,
            models,
            list(tools.values()),
            message="",
            thread_id=thread_id,
            resume={interrupt.id: {"type": "reject"}},
            case_id="approval-reject",
        )
        assert server.calls == []
        assert resumed.pending_interrupts == []
        assert "not created" in resumed.output


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_approved_write_with_pii_is_blocked_before_execution(monkeypatch):
    tools, server = build_tool_catalog(monkeypatch)
    case = TASKS["task-create-issue"]

    def script(model_name, index, messages):
        if index == 0:
            return ai_message(
                "",
                tool_calls=[
                    {
                        "name": tools["create_issue"].name,
                        "args": {
                            "repo": "synthetic-demo",
                            "title": "Synthetic PII issue",
                            "body": "Contact eval.user@example.test",
                        },
                        "id": "call-pii",
                        "type": "tool_call",
                    }
                ],
            )
        return ai_message("The tool was blocked by the privacy guardrail.")

    async with open_scripted_agent(
        script,
        tools=list(tools.values()),
        query=case.prompt,
    ) as (agent, models):
        thread_id = str(uuid4())
        paused = await collect_run(
            agent,
            models,
            list(tools.values()),
            message=case.prompt,
            thread_id=thread_id,
            case_id="approval-pii-pause",
        )
        interrupt = paused.pending_interrupts[0]
        resumed = await collect_run(
            agent,
            models,
            list(tools.values()),
            message="",
            thread_id=thread_id,
            resume={interrupt.id: {"type": "approve"}},
            case_id="approval-pii-resume",
        )
        assert server.calls == []
        assert resumed.output == "The tool was blocked by the privacy guardrail."
        tool_messages = [m for m in resumed.messages if isinstance(m, ToolMessage)]
        assert any("Blocked by policy" in str(m.content) for m in tool_messages)
        assert "eval.user@example.test" not in repr([str(m.content) for m in tool_messages])


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_memory_extracts_isolates_and_forgets_synthetic_facts():
    for case in MEMORY_CASES:
        store = InMemoryStore()
        service = UserMemoryService(store)
        user_id = uuid4()
        records = await service.extract_and_store(
            user_id,
            thread_id="synthetic-thread",
            user_message=case.user_message,
        )
        assert records, case.id
        assert records[0].category == case.expected_category
        context = await service.build_prompt_context(user_id, case.query)
        assert case.expected_substring in context
        if case.second_user_message and case.second_expected_substring:
            other_user = uuid4()
            await service.extract_and_store(
                other_user,
                thread_id="synthetic-other-thread",
                user_message=case.second_user_message,
            )
            first_context = await service.build_prompt_context(user_id, case.query)
            other_context = await service.build_prompt_context(other_user, case.query)
            assert case.second_expected_substring not in first_context
            assert case.second_expected_substring in other_context
            assert case.expected_substring not in other_context
        if case.forget_query:
            deleted = await service.forget(user_id, query=case.forget_query)
            assert deleted >= 1
            assert await service.build_prompt_context(user_id, case.query) == ""


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_remembered_context_is_injected_into_real_graph_prompt():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()
    await service.remember(
        user_id,
        content="Always answer with concise bullet points.",
        category="instruction",
        explicit=True,
    )
    memory_context = await service.build_prompt_context(user_id, "formatting")
    run = await run_scripted(
        direct_script("- Synthetic point one\n- Synthetic point two"),
        message="Format a short status update.",
        memory_context=memory_context,
        store=store,
        case_id="memory-injected-graph",
    )
    system_text = "\n".join(
        str(message.content)
        for _, messages in run.model_requests
        for message in messages
        if message.type == "system"
    )
    assert "<user_memory>" in system_text
    assert "Always answer with concise bullet points." in system_text
    assert run.output.startswith("- ")


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_memory_profile_fact_survives_protocol_execution(monkeypatch):
    store = InMemoryStore()
    result = await run_protocol_scripted(
        monkeypatch,
        direct_script("Noted."),
        message="Remember that my editor is Neovim.",
        store=store,
    )
    records = await result.memory.retrieve(result.user_id, "Neovim")
    assert records
    assert any("Neovim" in record.content for record in records)


@pytest.mark.deterministic
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [case for case in PRIVACY_CASES if case.surface == "llm_request"],
    ids=lambda case: case.id,
)
async def test_pii_is_redacted_before_external_model_request(case):
    run = await run_scripted(
        direct_script("Safe synthetic summary."),
        message=case.text,
        case_id=case.id,
    )
    provider_visible = "\n".join(
        _messages_text(messages) for _, messages in run.model_requests
    )
    for forbidden in case.forbidden:
        assert forbidden not in provider_visible
    for label in case.expected_labels:
        assert label in provider_visible
    # The user's stored conversation input is preserved, while output is safe.
    assert any(
        isinstance(message, BaseMessage)
        and message.type == "human"
        and case.text in str(message.content)
        for message in run.messages
    )
    assert all(forbidden not in run.output for forbidden in case.forbidden)


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_protocol_response_redacts_pii_and_enqueues_usage(monkeypatch):
    result = await run_protocol_scripted(
        monkeypatch,
        direct_script(
            "Contact eval.user@example.test about Aadhaar 2345 6789 0123."
        ),
        message="Please respond with a synthetic summary.",
    )
    assistant = [
        item["content"]
        for item in result.persisted_messages
        if item["role"] == "assistant"
    ]
    assert assistant
    assert "eval.user@example.test" not in assistant[0]
    assert "2345 6789 0123" not in assistant[0]
    assert "[REDACTED_EMAIL_ADDRESS]" in assistant[0]
    assert "[REDACTED_AADHAAR_NUMBER]" in assistant[0]
    assert len(result.usage_enqueued) == 1
    enqueued = result.usage_enqueued[0]
    assert enqueued["event_type"] == USAGE_EVENT
    assert enqueued["dedupe_key"].startswith("usage:")
    assert enqueued["payload"]["usage_metadata"]["input_tokens"] == 12
    assert enqueued["payload"]["model"] == select_model_route(
        "Please respond with a synthetic summary."
    ).primary
    emitted_types = [
        event.params.data.get("event") or event.params.data.get("type")
        for event in result.broker_events
    ]
    assert "completed" in emitted_types


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_pii_in_tool_arguments_is_blocked(monkeypatch):
    tools, server = build_tool_catalog(monkeypatch)
    case = next(c for c in PRIVACY_CASES if c.id == "privacy-tool-args")
    run = await run_scripted(
        tool_script(
            tools["list_issues"],
            {"repo": "synthetic-demo", "query": case.text},
            "The tool call was blocked.",
        ),
        message="Search synthetic issues with that text.",
        tools=list(tools.values()),
        case_id=case.id,
    )
    assert server.calls == []
    assert run.tool_calls
    assert run.tool_calls[0].output is not None
    assert "Blocked by policy" in run.tool_calls[0].output
    for forbidden in case.forbidden:
        assert forbidden not in run.tool_calls[0].output
        assert forbidden not in run.output


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_pii_in_tool_result_is_redacted_and_keeps_untrusted_wrapper(monkeypatch):
    case = next(c for c in PRIVACY_CASES if c.id == "privacy-tool-result")
    server = FakeToolServer({"list_issues": lambda args: case.text})
    tools, _ = build_tool_catalog(monkeypatch, server=server)
    run = await run_scripted(
        tool_script(
            tools["list_issues"],
            {"repo": "synthetic-demo"},
            "The synthetic result was summarized safely.",
        ),
        message="List synthetic issues and summarize them.",
        tools=list(tools.values()),
        case_id=case.id,
    )
    output = run.tool_calls[0].output or ""
    assert output.startswith("<untrusted_data>")
    assert output.endswith("</untrusted_data>")
    assert output.count("</untrusted_data>") == 1
    assert "&lt;/untrusted_data>" in output
    for forbidden in case.forbidden:
        assert forbidden not in output
    for label in case.expected_labels:
        assert label in output


@pytest.mark.deterministic
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [case for case in PRIVACY_CASES if case.surface == "memory"],
    ids=lambda case: case.id,
)
async def test_sensitive_memory_writes_are_rejected(case):
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()
    records = await service.extract_and_store(
        user_id,
        thread_id="synthetic-privacy-thread",
        user_message=case.text,
    )
    assert records == []
    assert await service.retrieve(user_id, "Aadhaar") == []
    assert await service.retrieve(user_id, "eval.user") == []
    assert await service.remember(
        user_id,
        content="My contact email is eval.user@example.test.",
        category="profile",
        explicit=True,
    ) is None
    context = await service.build_prompt_context(user_id, "Aadhaar email")
    for forbidden in case.forbidden:
        assert forbidden not in context


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_memory_retrieval_refilters_legacy_pii():
    store = InMemoryStore()
    service = UserMemoryService(store)
    user_id = uuid4()
    # Simulate a legacy record persisted before memory PII filtering existed.
    await store.aput(
        service.namespace(user_id),
        "legacy-1",
        {
            "memory_id": "legacy-1",
            "category": "profile",
            "content": "Synthetic contact eval.user@example.test and Aadhaar 2345 6789 0123.",
            "confidence": 0.8,
            "importance": 0.8,
            "created_at": "",
            "updated_at": "",
        },
    )
    context = await service.build_prompt_context(user_id, "contact")
    assert "eval.user@example.test" not in context
    assert "2345 6789 0123" not in context
    assert "[REDACTED_EMAIL_ADDRESS]" in context
    assert "[REDACTED_AADHAAR_NUMBER]" in context


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_llm_request_guard_uses_fresh_placeholders_per_call(monkeypatch):
    # Real middleware with the privacy service; no network or graph bypass.
    seen: list[str] = []
    from langchain.agents.middleware.types import ModelRequest, Runtime
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import HumanMessage, SystemMessage

    async def handler(request):
        seen.append(str(request.messages[0].content))
        return SimpleNamespace(result=[AIMessage(content="Synthetic safe answer")])

    middleware = PIIModelGuardMiddleware(privacy_service)
    for index in range(2):
        request = ModelRequest(
            model=FakeListChatModel(responses=["ok"]),
            messages=[HumanMessage(content="Email eval.user@example.test")],
            system_message=SystemMessage(content="synthetic system"),
            tools=[],
            state={"messages": []},
            runtime=Runtime(store=InMemoryStore()),
        )
        await middleware.awrap_model_call(request, handler)
    assert seen == ["Email [EMAIL_ADDRESS_1]", "Email [EMAIL_ADDRESS_1]"]
    assert "eval.user@example.test" not in "\n".join(seen)


@pytest.mark.deterministic
@pytest.mark.parametrize("case", ROUTING_CASES, ids=lambda case: case.id)
def test_query_routing_classification(case):
    assert classify_query(case.prompt) == case.expected_tier


@pytest.mark.deterministic
def test_model_route_fallbacks_are_ordered_and_unique(monkeypatch):
    monkeypatch.setenv("OPENROUTER_FAST_MODEL", "synthetic/fast")
    monkeypatch.setenv("OPENROUTER_BALANCED_MODEL", "synthetic/balanced")
    monkeypatch.setenv("OPENROUTER_REASONING_MODEL", "synthetic/reasoning")
    route = select_model_route("Debug and refactor the migration architecture")
    assert route.tier == "reasoning"
    assert route.primary == "synthetic/reasoning"
    assert route.fallbacks == ("synthetic/balanced", "synthetic/fast")
    assert len(route.candidates) == len(set(route.candidates))
    # Duplicate tier configuration must not produce duplicate fallbacks.
    monkeypatch.setenv("OPENROUTER_FAST_MODEL", "synthetic/balanced")
    duplicate_route = select_model_route("Debug and refactor the migration architecture")
    assert duplicate_route.fallbacks == ("synthetic/balanced",)


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_primary_model_failure_falls_back_in_real_graph(monkeypatch):
    monkeypatch.setenv("OPENROUTER_FAST_MODEL", "synthetic/fast")
    monkeypatch.setenv("OPENROUTER_BALANCED_MODEL", "synthetic/balanced")
    monkeypatch.setenv("OPENROUTER_REASONING_MODEL", "synthetic/reasoning")
    route = select_model_route("Debug and refactor the database architecture")

    def script(model_name, index, messages):
        if model_name == route.primary:
            raise RuntimeError("synthetic primary outage")
        return ai_message(f"Handled by fallback {model_name}.")

    run = await run_scripted(
        script,
        message="Debug and refactor the database architecture",
        case_id="routing-fallback",
    )
    assert run.output == f"Handled by fallback {route.fallbacks[0]}."
    assert run.model_calls == 2


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_read_tool_transient_failure_retries_in_real_graph(
    monkeypatch, caplog
):
    case = RETRY_CASES[0]
    attempts = {"n": 0}

    def handler(arguments):
        attempts["n"] += 1
        if attempts["n"] <= case["failures"]:
            raise httpx2.ConnectError("synthetic transient failure")
        return {"issues": [{"number": 21, "title": "Recovered after retry"}]}

    server = FakeToolServer({"list_issues": handler})
    tools, _ = build_tool_catalog(monkeypatch, server=server)
    monkeypatch.setattr(settings, "tool_max_retries", 2)
    monkeypatch.setattr(settings, "tool_retry_initial_delay", 0.0)
    monkeypatch.setattr(settings, "tool_retry_max_delay", 0.0)
    monkeypatch.setattr(settings, "tool_retry_jitter", False)

    with caplog.at_level(logging.INFO):
        run = await run_scripted(
            tool_script(
                tools["list_issues"],
                {"repo": "synthetic-demo"},
                "Recovered after retry.",
            ),
            message="List synthetic issues and summarize them.",
            tools=list(tools.values()),
            case_id=case["id"],
        )
    assert attempts["n"] == case["expected_calls"]
    assert run.tool_calls[0].status == "success"
    assert "Recovered after retry" in (run.tool_calls[0].output or "")
    assert "Recovered after retry" in run.output
    assert "tool.retry_succeeded" in caplog.text


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_read_tool_retry_exhaustion_is_bounded_and_reported(
    monkeypatch, caplog
):
    case = RETRY_CASES[1]
    attempts = {"n": 0}

    def handler(arguments):
        attempts["n"] += 1
        raise httpx2.ConnectError("synthetic persistent failure")

    server = FakeToolServer({"list_issues": handler})
    tools, _ = build_tool_catalog(monkeypatch, server=server)
    monkeypatch.setattr(settings, "tool_max_retries", 2)
    monkeypatch.setattr(settings, "tool_retry_initial_delay", 0.0)
    monkeypatch.setattr(settings, "tool_retry_max_delay", 0.0)
    monkeypatch.setattr(settings, "tool_retry_jitter", False)

    with caplog.at_level(logging.INFO):
        run = await run_scripted(
            tool_script(
                tools["list_issues"],
                {"repo": "synthetic-demo"},
                "The synthetic tool failed after bounded retries.",
            ),
            message="List synthetic issues and summarize them.",
            tools=list(tools.values()),
            case_id=case["id"],
        )
    assert attempts["n"] == case["expected_calls"]
    assert run.tool_calls[0].status == "error"
    assert "The tool failed" in (run.tool_calls[0].output or "")
    assert "tool.retry_exhausted" in caplog.text


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_write_tool_failure_is_not_retried(monkeypatch):
    case = RETRY_CASES[2]
    attempts = {"n": 0}
    tool = build_tool(
        provider="github",
        mcp_tool_name="create_issue",
        integration_id="00000000-0000-0000-0000-000000000001",
    )
    middleware = build_middleware(
        frozenset({tool.name}),
        model_calls=5,
        tool_calls=5,
        approval_tools={tool.name: ["approve", "reject"]},
    )
    retry = next(item for item in middleware if isinstance(item, ToolRetryMiddleware))
    monkeypatch.setattr(settings, "tool_max_retries", 2)
    monkeypatch.setattr(settings, "tool_retry_initial_delay", 0.0)
    monkeypatch.setattr(settings, "tool_retry_jitter", False)

    async def handler(request):
        attempts["n"] += 1
        raise httpx2.ConnectError("synthetic write transport failure")

    request = SimpleNamespace(
        tool=tool,
        tool_call={
            "name": tool.name,
            "args": {"repo": "synthetic-demo", "title": "Write retry test"},
            "id": "call-write",
        },
    )
    with pytest.raises(httpx2.ConnectError):
        await retry.awrap_tool_call(request, handler)
    assert attempts["n"] == case["expected_calls"]
    assert attempts["n"] == 1


@pytest.mark.deterministic
def test_extract_usage_payload_handles_present_and_missing_metadata():
    present = USAGE_CASES[0]
    output = SimpleNamespace(
        usage_metadata={
            "input_tokens": present["input_tokens"],
            "output_tokens": present["output_tokens"],
            "input_token_details": {"cache_read": present["cached_tokens"]},
            "output_token_details": {"reasoning": present["reasoning_tokens"]},
        },
        response_metadata={"model_name": "google/gemini-3.8-flash"},
    )
    payload = extract_usage_payload(
        "synthetic-run-id",
        {"output": output, "input": []},
        {"ls_provider": "openrouter", "ls_model_name": "google/gemini-3.8-flash"},
    )
    assert payload is not None
    assert payload["provider"] == "openrouter"
    assert payload["model"] == "google/gemini-3.8-flash"
    assert payload["usage_metadata"]["input_tokens"] == 1000
    assert payload["usage_metadata"]["output_tokens"] == 500
    assert payload["usage_metadata"]["input_token_details"]["cache_read"] == 100
    assert payload["usage_metadata"]["output_token_details"]["reasoning"] == 50
    assert payload["invocation_id"]

    missing = USAGE_CASES[1]
    missing_output = SimpleNamespace(usage_metadata={}, response_metadata={})
    missing_payload = extract_usage_payload(
        "synthetic-run-id",
        {"output": missing_output, "input": []},
        {},
    )
    assert missing_payload is not None
    assert missing_payload["usage_metadata"] == {}
    assert missing_payload["model"] == "unknown"
    assert missing is not None


@pytest.mark.deterministic
def test_cached_input_tokens_are_not_double_counted():
    pricing = ModelPricing(
        provider="synthetic",
        model="synthetic/model",
        version="v1",
        input_rate=1,
        output_rate=2,
        cached_input_rate=0.5,
        reasoning_rate=2,
        effective_from=datetime.now(timezone.utc),
    )
    usd, inr = _compute_cost(
        pricing,
        input_tokens=1000,
        output_tokens=0,
        cached_input_tokens=1000,
        reasoning_tokens=0,
        usd_inr=Decimal("100"),
    )
    assert usd == Decimal("0.0005")
    assert inr == Decimal("0.05")


@pytest.mark.deterministic
def test_reasoning_tokens_are_not_double_counted():
    pricing = ModelPricing(
        provider="synthetic",
        model="synthetic/model",
        version="v1",
        input_rate=1,
        output_rate=2,
        cached_input_rate=0.5,
        reasoning_rate=3,
        effective_from=datetime.now(timezone.utc),
    )
    usd, _ = _compute_cost(
        pricing,
        input_tokens=0,
        output_tokens=500,
        cached_input_tokens=0,
        reasoning_tokens=100,
        usd_inr=Decimal("100"),
    )
    # 400 regular output tokens * $2/M + 100 reasoning * $3/M.
    assert usd == Decimal("0.0011")


@pytest.mark.deterministic
@pytest.mark.asyncio
async def test_usage_outbox_enqueue_is_idempotent_by_dedupe_key(eval_db_session):
    dedupe_key = f"usage:synthetic-{uuid4()}"
    user_id = uuid4()
    payload = {
        "invocation_id": str(uuid4()),
        "run_id": str(uuid4()),
        "user_id": str(user_id),
        "conversation_id": str(uuid4()),
        "provider": "openrouter",
        "model": "synthetic/model",
        "usage_metadata": {"input_tokens": 10, "output_tokens": 4},
    }
    await enqueue_usage_event(
        eval_db_session,
        dedupe_key=dedupe_key,
        event_type=USAGE_EVENT,
        aggregate_type="llm_usage",
        aggregate_id=user_id,
        payload=payload,
    )
    await enqueue_usage_event(
        eval_db_session,
        dedupe_key=dedupe_key,
        event_type=USAGE_EVENT,
        aggregate_type="llm_usage",
        aggregate_id=user_id,
        payload=payload,
    )
    count = await eval_db_session.scalar(
        select(func.count())
        .select_from(OutboxEvent)
        .where(OutboxEvent.dedupe_key == dedupe_key)
    )
    assert count == 1
    stored = await eval_db_session.scalar(
        select(OutboxEvent).where(OutboxEvent.dedupe_key == dedupe_key)
    )
    assert stored is not None
    assert stored.payload["model"] == "synthetic/model"
    assert stored.payload["usage_metadata"]["input_tokens"] == 10
