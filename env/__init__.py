"""Stage 1 local Gym environment, sandbox, corpus builder, and hybrid retriever."""

import os
import sys

# Prevent JAX/XLA/TF (transitively imported via bm25s on Colab) from preallocating 75% GPU VRAM
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_JAX", "0")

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
