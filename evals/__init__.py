"""Offline-first DeepEval evaluation suite for the real AgentOS backend."""

import os

# Do not send DeepEval/PostHog telemetry from local or CI evals.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
