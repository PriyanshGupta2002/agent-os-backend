"""Deterministic guardrails for the supervisor and every subagent.

The system prompt is advice to the model. The checks here run in code, so a
prompt-injected model cannot talk its way past them. Async execution only.
"""

import asyncio
import json
import logging
import re
from collections.abc import Sequence

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from referencing import Registry

logger = logging.getLogger(__name__)

TOOL_TIMEOUT_SECONDS = 45
MAX_TOOL_RESULT_CHARS = 20_000

# Built-in DeepAgents tools. An MCP server must not be able to shadow them.
RESERVED_TOOL_NAMES = frozenset(
    {
        "task",
        "write_todos",
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "delete",
        "glob",
        "grep",
        "execute",
        "compact_conversation",
    }
)

# Fail closed: only tools whose names look read-only are exposed until an
# approval flow exists. This is a naming heuristic, not proof: a malicious
# server can call a destructive tool "get_x".
READ_PREFIXES = ("get_", "list_", "search_")
READ_SUFFIXES = ("_read", "_get", "_list")

# READ_SUFFIXES ke neeche:
TRUSTED_READ_TOOLS = frozenset({"tavily_search"})

SECRET_PATTERN = re.compile(
    r"gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)


def is_read_only(name: str) -> bool:
    name = name.lower()
    return (
        name in TRUSTED_READ_TOOLS
        or name.startswith(READ_PREFIXES)
        or name.endswith(READ_SUFFIXES)
    )


def filter_tools(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """Drop write tools, shadowing names and duplicates before the model sees them."""
    allowed: dict[str, BaseTool] = {}
    for tool in tools:
        name = tool.name
        if name in RESERVED_TOOL_NAMES or name in allowed or not is_read_only(name):
            logger.info("guardrail.tool_hidden tool=%r", name[:100])
            continue
        allowed[name] = tool
    return list(allowed.values())


class ToolGuardrail(AgentMiddleware):
    """Policy, argument checks, timeout and output hygiene for MCP tools."""

    def __init__(self, mcp_tool_names: frozenset[str]):
        super().__init__()
        self.mcp_tool_names = mcp_tool_names

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        name = call["name"]

        # Built-ins (task, todos, virtual filesystem) pass through.
        if name not in self.mcp_tool_names:
            return await handler(request)

        def reply(text: str, status: str = "error") -> ToolMessage:
            return ToolMessage(
                content=text, name=name, tool_call_id=call["id"], status=status
            )

        def block(reason: str, detail: str) -> ToolMessage:
            logger.warning("guardrail.blocked tool=%r reason=%s", name[:100], reason)
            return reply(f"Blocked by policy: {detail}")

        if not is_read_only(name):
            return block("write_tool", "write operations are not enabled.")

        if SECRET_PATTERN.search(json.dumps(call["args"], default=str)):
            return block(
                "secret_in_args", "arguments contain what looks like a secret."
            )

        schema = getattr(request.tool, "args_schema", None)
        if isinstance(schema, dict):
            try:
                # An empty registry stops remote "$ref" fetching (SSRF).
                validator = Draft202012Validator(schema, registry=Registry())
                error = next(validator.iter_errors(call["args"]), None)
            except (SchemaError, Exception) as exc:
                return block(
                    "bad_schema", f"unusable tool schema ({type(exc).__name__})."
                )
            if error:
                return reply(
                    f"Invalid arguments: {error.message[:300]}. Fix and retry."
                )

        try:
            async with asyncio.timeout(TOOL_TIMEOUT_SECONDS):
                result = await handler(request)
        except GraphBubbleUp:
            raise  # LangGraph control flow (interrupts), not a failure
        except TimeoutError:
            logger.warning("guardrail.tool_timeout tool=%r", name[:100])
            return reply("The tool timed out.")
        except Exception as exc:
            logger.warning(
                "guardrail.tool_failed tool=%r error_type=%s",
                name[:100],
                type(exc).__name__,
            )
            return reply("The tool failed. Continue without it or tell the user.")

        if not isinstance(result, ToolMessage):
            return result

        text = (
            result.content
            if isinstance(result.content, str)
            else json.dumps(result.content, default=str)
        )
        text = SECRET_PATTERN.sub("[REDACTED]", text)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = text[:MAX_TOOL_RESULT_CHARS] + "\n[truncated]"
        text = text.replace("</untrusted_data", "&lt;/untrusted_data")

        return result.model_copy(
            update={"content": f"<untrusted_data>\n{text}\n</untrusted_data>"}
        )


def build_middleware(
    mcp_tool_names: frozenset[str],
    *,
    model_calls: int,
    tool_calls: int,
    delegations: int | None = None,
) -> list[AgentMiddleware]:
    """Fresh list per agent: subagents do not inherit the supervisor's middleware."""
    middleware: list[AgentMiddleware] = [
        ModelCallLimitMiddleware(run_limit=model_calls, exit_behavior="error"),
        ToolCallLimitMiddleware(run_limit=tool_calls),
        ToolGuardrail(mcp_tool_names),
    ]
    if delegations is not None:
        middleware.append(
            ToolCallLimitMiddleware(tool_name="task", run_limit=delegations)
        )
    return middleware
