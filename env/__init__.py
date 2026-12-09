"""Stage 1 local Gym environment, sandbox, corpus builder, and hybrid retriever."""

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from env.gym_env import (
    ALLOWED_TOOLS,
    SYSTEM_PROMPT,
    MultiTurnAgentEnv,
    ParsedAction,
    StepResult,
    compute_em,
    compute_f1,
    format_tool_response,
    normalize_answer,
    parse_agent_response,
)
from env.python_sandbox import SandboxResult, python_exec, truncate_output
from env.retriever import HybridRetriever, SearchResult, set_default_retriever, wiki_search

__all__ = [
    "ALLOWED_TOOLS",
    "HybridRetriever",
    "MultiTurnAgentEnv",
    "ParsedAction",
    "SYSTEM_PROMPT",
    "SandboxResult",
    "SearchResult",
    "StepResult",
    "compute_em",
    "compute_f1",
    "format_tool_response",
    "normalize_answer",
    "parse_agent_response",
    "python_exec",
    "set_default_retriever",
    "truncate_output",
    "wiki_search",
]
