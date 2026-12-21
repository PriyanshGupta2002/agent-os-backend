from enum import StrEnum


class ToolPolicy(StrEnum):
    READ = "read"
    WRITE = "write"
    DENIED = "denied"


# Custom MCP servers cannot be allowlisted by identity, so reads are matched
# by name. Writes are never allowed outside the explicit GitHub allowlist.
READ_PREFIXES = ("get_", "list_", "search_")
READ_SUFFIXES = ("_read", "_get", "_list")

READ_ONLY_TOOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("tavily", "tavily_search"),
        ("github", "get_commit"),
        ("github", "get_file_contents"),
        ("github", "get_issue"),
        ("github", "get_me"),
        ("github", "get_pull_request"),
        ("github", "get_job_logs"),
        ("github", "list_branches"),
        ("github", "list_commits"),
        ("github", "list_issues"),
        ("github", "list_pull_requests"),
        ("github", "list_repositories"),
        ("github", "list_releases"),
        ("github", "list_workflows"),
        ("github", "search_code"),
        ("github", "search_issues"),
        ("github", "search_pull_requests"),
        ("github", "search_repositories"),
        ("github", "search_users"),
    }
)

# Destructive operations (delete, merge) are intentionally not allowlisted.
APPROVAL_REQUIRED_TOOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("github", "add_issue_comment"),
        ("github", "create_branch"),
        ("github", "create_issue"),
        ("github", "create_pull_request"),
        ("github", "create_release"),
        ("github", "create_repository"),
        ("github", "create_or_update_file"),
        ("github", "push_files"),
        ("github", "update_issue"),
        ("github", "update_pull_request"),
        ("github", "update_release"),
    }
)

# Content-producing writes where the reviewer may answer on the tool's behalf
# instead of executing the call (HITL "respond" decision).
RESPOND_ALLOWED_TOOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("github", "add_issue_comment"),
        ("github", "create_issue"),
        ("github", "create_pull_request"),
        ("github", "create_release"),
        ("github", "create_repository"),
        ("github", "create_or_update_file"),
        ("github", "push_files"),
        ("github", "update_issue"),
        ("github", "update_pull_request"),
        ("github", "update_release"),
    }
)

APPROVE_OR_REJECT = ("approve", "reject")
APPROVE_REJECT_OR_RESPOND = ("approve", "reject", "respond")


def classify_tool(provider: object, tool_name: object) -> ToolPolicy:
    if not isinstance(provider, str) or not isinstance(tool_name, str):
        return ToolPolicy.DENIED

    normalized_provider = provider.casefold()
    normalized_name = tool_name.casefold()
    identity = (normalized_provider, normalized_name)

    if normalized_provider == "github":
        if identity in READ_ONLY_TOOLS:
            return ToolPolicy.READ
        if identity in APPROVAL_REQUIRED_TOOLS:
            return ToolPolicy.WRITE
        return ToolPolicy.DENIED

    if identity in READ_ONLY_TOOLS:
        return ToolPolicy.READ

    if normalized_provider != "tavily" and (
        normalized_name.startswith(READ_PREFIXES)
        or normalized_name.endswith(READ_SUFFIXES)
    ):
        return ToolPolicy.READ

    return ToolPolicy.DENIED


def allowed_decisions(provider: object, tool_name: object) -> tuple[str, ...]:
    if classify_tool(provider, tool_name) != ToolPolicy.WRITE:
        return ()
    identity = (str(provider).casefold(), str(tool_name).casefold())
    if identity in RESPOND_ALLOWED_TOOLS:
        return APPROVE_REJECT_OR_RESPOND
    return APPROVE_OR_REJECT
