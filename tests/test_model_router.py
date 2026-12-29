from types import SimpleNamespace
from unittest.mock import Mock

from langchain.agents.middleware import ModelFallbackMiddleware

from agents import model_router, supervisor
from agents.model_router import classify_query, select_model_route


def test_classify_query_selects_tiers():
    assert classify_query("hey!") == "fast"
    assert classify_query("thanks") == "fast"
    assert classify_query("What is the capital of France?") == "fast"
    assert classify_query("Please create a GitHub issue for this request") == "balanced"
    assert (
        classify_query(
            "Debug this traceback and refactor the architecture for performance"
        )
        == "reasoning"
    )
    assert classify_query("") == "balanced"
    assert classify_query("x" * 800) == "reasoning"


def test_select_model_route_includes_ordered_fallbacks(monkeypatch):
    monkeypatch.setenv("OPENROUTER_FAST_MODEL", "fast-model")
    monkeypatch.setenv("OPENROUTER_BALANCED_MODEL", "balanced-model")
    monkeypatch.setenv("OPENROUTER_REASONING_MODEL", "reasoning-model")

    fast_route = select_model_route("hello")
    assert fast_route.primary == "fast-model"
    assert fast_route.fallbacks == ("balanced-model", "reasoning-model")

    balanced_route = select_model_route("create a repository")
    assert balanced_route.primary == "balanced-model"
    assert balanced_route.fallbacks == ("fast-model", "reasoning-model")

    reasoning_route = select_model_route(
        "Analyze and debug this code for security issues"
    )
    assert reasoning_route.primary == "reasoning-model"
    assert reasoning_route.fallbacks == ("balanced-model", "fast-model")


def test_select_model_route_deduplicates_same_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_FAST_MODEL", "same-model")
    monkeypatch.setenv("OPENROUTER_BALANCED_MODEL", "same-model")
    monkeypatch.setenv("OPENROUTER_REASONING_MODEL", "reasoning-model")

    route = select_model_route("hello")
    assert route.primary == "same-model"
    assert route.fallbacks == ("reasoning-model",)


def test_create_agent_uses_query_route_and_fallback_middleware(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_FAST_MODEL", "fast-model")
    monkeypatch.setenv("OPENROUTER_BALANCED_MODEL", "balanced-model")
    monkeypatch.setenv("OPENROUTER_REASONING_MODEL", "reasoning-model")

    captured = {}

    def mock_create_deep_agent(**kwargs):
        captured.update(kwargs)
        return object()

    def fake_build_chat_model(model_name):
        return SimpleNamespace(model_name=model_name)

    monkeypatch.setattr(
        model_router,
        "build_chat_model",
        fake_build_chat_model,
    )
    monkeypatch.setattr(
        supervisor,
        "build_chat_model",
        fake_build_chat_model,
    )
    monkeypatch.setattr(supervisor, "create_deep_agent", mock_create_deep_agent)

    supervisor.create_agent(
        checkpointer=Mock(),
        query="Debug this traceback and refactor the architecture",
    )

    assert captured["model"].model_name == "reasoning-model"
    supervisor_fallbacks = [
        middleware
        for middleware in captured["middleware"]
        if isinstance(middleware, ModelFallbackMiddleware)
    ]
    assert len(supervisor_fallbacks) == 1
    assert [model.model_name for model in supervisor_fallbacks[0].models] == [
        "balanced-model",
        "fast-model",
    ]
    for subagent in captured["subagents"]:
        fallbacks = [
            middleware
            for middleware in subagent["middleware"]
            if isinstance(middleware, ModelFallbackMiddleware)
        ]
        assert len(fallbacks) == 1
