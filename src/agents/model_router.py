"""Query-aware model routing with ordered fallback models."""

from dataclasses import dataclass
import logging
import os
import re
from typing import Literal

from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_openrouter import ChatOpenRouter

logger = logging.getLogger(__name__)

ModelTier = Literal["fast", "balanced", "reasoning"]

_DEFAULT_MODELS: dict[ModelTier, str] = {
    "fast": "google/gemini-3.7-flash",
    "balanced": "google/gemini-3.8-flash",
    "reasoning": "google/gemini-3.1-pro-preview",
}
_ENV_KEYS: dict[ModelTier, str] = {
    "fast": "OPENROUTER_FAST_MODEL",
    "balanced": "OPENROUTER_BALANCED_MODEL",
    "reasoning": "OPENROUTER_REASONING_MODEL",
}
_FALLBACK_ORDER: tuple[ModelTier, ...] = ("balanced", "fast", "reasoning")

_GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|hey|hiya|thanks|thank you|good (?:morning|afternoon|evening)"
    r"|how are you|what'?s up|ok|okay|cool|nice|bye|goodbye)[!.?\s]*$",
    re.IGNORECASE,
)
_COMPLEX_PATTERN = re.compile(
    r"\b(?:code|coding|program|programming|debug|bug|error|traceback|exception"
    r"|refactor|architecture|design|implement|algorithm|analy[sz]e|compare"
    r"|research|investigate|plan|step[- ]by[- ]step|migrate|migration|sql"
    r"|regex|math|prove|optimi[sz]e|performance|security|review|audit"
    r"|multi[- ]step|reasoning)\b",
    re.IGNORECASE,
)
_TASK_PATTERN = re.compile(
    r"\b(?:create|build|write|fix|add|update|delete|remove|send|search|find"
    r"|list|open|run|execute|deploy|generate|summari[sz]e|translate|draft"
    r"|email|repo|repository|issue|pull request|branch|file|code)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ModelRoute:
    tier: ModelTier
    primary: str
    fallbacks: tuple[str, ...]

    @property
    def candidates(self) -> tuple[str, ...]:
        return (self.primary, *self.fallbacks)


def configured_models() -> dict[ModelTier, str]:
    """Read the configured model for each tier, falling back to defaults."""
    models: dict[ModelTier, str] = {}
    for tier, default in _DEFAULT_MODELS.items():
        configured = os.getenv(_ENV_KEYS[tier], "").strip()
        models[tier] = configured or default
    return models


def classify_query(query: str | None) -> ModelTier:
    """Choose a model tier from the user's message."""
    text = (query or "").strip()
    if not text:
        return "balanced"
    if _GREETING_PATTERN.fullmatch(text):
        return "fast"
    if len(text) > 700 or _COMPLEX_PATTERN.search(text):
        return "reasoning"
    if len(text) <= 120 and not _TASK_PATTERN.search(text):
        return "fast"
    return "balanced"


def select_model_route(query: str | None) -> ModelRoute:
    """Return the primary model and ordered fallbacks for a query."""
    tier = classify_query(query)
    models = configured_models()
    primary = models[tier]
    fallbacks = tuple(
        model
        for candidate_tier in _FALLBACK_ORDER
        if (model := models[candidate_tier]) != primary
    )
    # Drop duplicates in case an operator configures two tiers to the same model.
    fallbacks = tuple(dict.fromkeys(fallbacks))
    route = ModelRoute(tier=tier, primary=primary, fallbacks=fallbacks)
    logger.debug(
        "model_router.selected tier=%s primary=%s fallbacks=%s",
        route.tier,
        route.primary,
        route.fallbacks,
    )
    return route


def build_chat_model(model_name: str) -> ChatOpenRouter:
    return ChatOpenRouter(
        model=model_name,
        temperature=0,
        timeout=60_000,  # milliseconds
        max_retries=2,
        max_tokens=8_192,
    )


def build_fallback_middleware(
    route: ModelRoute,
) -> ModelFallbackMiddleware | None:
    """Create fallback middleware for all fallback models of a route."""
    fallback_models = [
        build_chat_model(model_name) for model_name in route.fallbacks
    ]
    if not fallback_models:
        return None
    return ModelFallbackMiddleware(*fallback_models)
