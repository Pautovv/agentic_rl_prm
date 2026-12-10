"""Stage 5: PRM-Guided Beam Search & Two-Phase Best-of-N Test-Time Compute Scaling."""

import os

# Must execute before inference.common -> env.retriever -> bm25s -> jax imports on Colab
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_JAX", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from inference.common import (
    AGGREGATION_METHODS,
    compute_all_aggregations,
    select_eval_subset,
)

__all__ = [
    "AGGREGATION_METHODS",
    "compute_all_aggregations",
    "select_eval_subset",
]
