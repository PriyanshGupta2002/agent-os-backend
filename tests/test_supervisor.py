from unittest.mock import Mock

from agents import supervisor


def test_create_agent_accepts_dynamic_tools(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    fake_agent = object()
    fake_tools = []
    for name in ("list_issues", "create_issue", "delete_repo"):
        tool = Mock()
        tool.name = name
        tool.metadata = {
            "provider": "github",
            "mcp_tool_name": name,
        }
        fake_tools.append(tool)
    captured = {}

    def mock_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return fake_agent

    monkeypatch.setattr(
        supervisor,
        "create_deep_agent",
        mock_create_deep_agent,
    )

    result = supervisor.create_agent(
        checkpointer=Mock(),
        tools=fake_tools,
    )

    assert result is fake_agent
    assert captured["tools"] == fake_tools[:2]
    specs = {spec["name"]: spec for spec in captured["subagents"]}
    assert specs["researcher"]["tools"] == fake_tools[:1]
    assert specs["email-writer"]["tools"] == []
    assert all(spec["middleware"] for spec in specs.values())
    hitl = [
        middleware
        for middleware in captured["middleware"]
        if type(middleware).__name__ == "HumanInTheLoopMiddleware"
    ]
    assert len(hitl) == 1
    assert hitl[0].interrupt_on["create_issue"]["allowed_decisions"] == [
        "approve",
        "reject",
        "respond",
    ]


def test_create_agent_without_tools_remains_compatible(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    fake_agent = object()
    captured = {}

    def mock_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return fake_agent

    monkeypatch.setattr(
        supervisor,
        "create_deep_agent",
        mock_create_deep_agent,
    )

    result = supervisor.create_agent(
        checkpointer=Mock(),
    )

    assert result is fake_agent
    assert captured["tools"] == []
