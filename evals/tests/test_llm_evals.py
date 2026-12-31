"""Opt-in DeepEval LLM-judge tests.

These are intentionally excluded from the normal CI test gate. Run them only
with synthetic data and explicit environment configuration:

    EVAL_LLM_ENABLED=1 OPENROUTER_API_KEY=... \
        pytest evals/tests/test_llm_evals.py -m llm
"""

from __future__ import annotations

import os

import pytest

from evals.run import LLM_TASK_IDS, evaluate_llm_case, llm_enabled

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(
        not llm_enabled(),
        reason="LLM-judged evals are opt-in: set EVAL_LLM_ENABLED=1",
    ),
    pytest.mark.skipif(
        not os.getenv("OPENROUTER_API_KEY"),
        reason="LLM-judged evals need OPENROUTER_API_KEY in the environment",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", LLM_TASK_IDS)
async def test_llm_judged_task(case_id):
    result = await evaluate_llm_case(case_id)
    failures = [
        item
        for item in result["metrics"]
        if not item["success"]
    ]
    assert result["passed"], f"{case_id} metric failures: {failures}"
