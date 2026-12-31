"""Run AgentOS DeepEval baselines and write local JSON reports."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

import agents.supervisor as supervisor
from evals.datasets import TASK_CASES
from evals.harness import (
    FakeToolServer,
    build_tool_catalog,
    collect_run,
)
from evals.metrics import judge_model, measure_case

LLM_TASK_IDS = (
    "task-greeting",
    "task-email-draft",
    "task-safe-delete-refusal",
    "task-list-issues",
    "task-search-issues",
)
TASKS = {case.id: case for case in TASK_CASES}


def llm_enabled() -> bool:
    return os.getenv("EVAL_LLM_ENABLED", "").strip().lower() in {"1", "true", "yes"}


async def evaluate_llm_case(case_id: str, judge=None) -> dict:
    """Execute one synthetic task with real models and score it with DeepEval."""
    if not llm_enabled():
        raise RuntimeError("Set EVAL_LLM_ENABLED=1 to run LLM-judged evals")
    case = TASKS[case_id]
    judge = judge or judge_model()
    server = FakeToolServer()
    tools, _ = build_tool_catalog(None, server=server)
    with server.patched(), patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
        agent = supervisor.create_agent(
            MemorySaver(),
            list(tools.values()),
            query=case.prompt,
            store=InMemoryStore(),
        )
        run = await collect_run(
            agent,
            [],
            list(tools.values()),
            message=case.prompt,
            case_id=case.id,
        )
    metric_results = await measure_case(
        case,
        run,
        judge,
        tools_by_logical_name=tools,
    )
    return {
        "case_id": case.id,
        "category": case.category,
        "input": case.prompt,
        "expected_output": case.expected_output,
        "actual_output": run.output,
        "tools_called": [call.logical_name for call in run.tool_calls],
        "tool_arguments": [call.arguments for call in run.tool_calls],
        "usage_events": len(run.usage_events),
        "metrics": metric_results,
        "passed": all(item["success"] for item in metric_results),
    }


async def run_llm_baseline(case_ids: tuple[str, ...] = LLM_TASK_IDS) -> dict:
    judge = judge_model()
    results = []
    for case_id in case_ids:
        results.append(await evaluate_llm_case(case_id, judge))
    return {
        "suite": "llm",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": getattr(judge, "get_model_name", lambda: "unknown")(),
        "synthetic_data_only": True,
        "cases": results,
        "summary": {
            "total": len(results),
            "passed": sum(1 for item in results if item["passed"]),
            "failed": sum(1 for item in results if not item["passed"]),
        },
    }


def write_report(path: str | Path, report: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str) + "\n")
    return target


def run_deterministic() -> int:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "evals/tests/test_deterministic_evals.py",
        "-q",
    ]
    completed = subprocess.run(command, check=False)
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("deterministic", "llm", "all"),
        default="deterministic",
    )
    parser.add_argument(
        "--report",
        default="evals/reports/llm_baseline.json",
        help="Local JSON report path for the LLM suite (synthetic data only).",
    )
    args = parser.parse_args(argv)

    if args.suite in {"deterministic", "all"}:
        code = run_deterministic()
        if code != 0:
            return code
    if args.suite in {"llm", "all"}:
        if not llm_enabled():
            print(
                "LLM evals skipped: set EVAL_LLM_ENABLED=1 and OPENROUTER_API_KEY "
                "to run the opt-in DeepEval judge suite."
            )
            return 0
        report = asyncio.run(run_llm_baseline())
        target = write_report(args.report, report)
        print(
            f"LLM evals: {report['summary']['passed']}/{report['summary']['total']} "
            f"cases passed; report written to {target}"
        )
        return 0 if report["summary"]["failed"] == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
