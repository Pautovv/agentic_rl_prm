"""Shared utilities for Stage 5 test-time compute scaling (Best-of-N & Beam Search)."""

from __future__ import annotations

import copy
import gc
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from env.gym_env import MultiTurnAgentEnv
from prm.model import _aggregate_step_scores
from utils.config import resolve_artifacts_dir, resolve_project_root
from utils.io import ensure_dir

AGGREGATION_METHODS: tuple[str, ...] = ("min", "mean", "product", "last")


def select_eval_subset(
    questions: Sequence[dict[str, Any]],
    limit: int | None,
    *,
    stratified: bool = True,
) -> list[dict[str, Any]]:
    """Select an evaluation subset, optionally stratified across dataset sources.

    Preserves the relative order within each source so smaller stratified limits
    (e.g. 10, 200, 400) form nested subsets for seamless `--resume` across runs.
    """
    if limit is None or int(limit) >= len(questions):
        return [dict(q) for q in questions]
    cap = int(limit)
    if cap <= 0:
        return []
    if not stratified:
        return [dict(q) for q in questions[:cap]]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in questions:
        src = str(q.get("source", "unknown")).lower()
        grouped[src].append(dict(q))

    ordered_sources: list[str] = []
    for preferred in ("hotpotqa", "musique"):
        if preferred in grouped:
            ordered_sources.append(preferred)
    for src in sorted(grouped):
        if src not in ordered_sources:
            ordered_sources.append(src)

    total = len(questions)
    # Allocate integer counts proportionally using largest-remainder rounding
    exact_shares = [(src, cap * len(grouped[src]) / total) for src in ordered_sources]
    allocations: dict[str, int] = {
        src: min(len(grouped[src]), int(share)) for src, share in exact_shares
    }
    remaining = cap - sum(allocations.values())
    if remaining > 0:
        remainders = sorted(
            exact_shares,
            key=lambda item: (-(item[1] - int(item[1])), ordered_sources.index(item[0])),
        )
        for src, _ in remainders:
            if remaining <= 0:
                break
            if allocations[src] < len(grouped[src]):
                allocations[src] += 1
                remaining -= 1
        # Second pass if a source hit its pool cap
        while remaining > 0:
            progressed = False
            for src in ordered_sources:
                if allocations[src] < len(grouped[src]):
                    allocations[src] += 1
                    remaining -= 1
                    progressed = True
                    if remaining <= 0:
                        break
            if not progressed:
                break

    selected: list[dict[str, Any]] = []
    for src in ordered_sources:
        selected.extend(grouped[src][: allocations[src]])
    return selected


def resolve_stage5_output_dir(cfg: dict[str, Any]) -> Path:
    """Resolve Stage 5 output directory on Google Drive (or local artifacts/eval/stage5)."""
    proj_root = resolve_project_root(cfg)
    configured = cfg.get("eval", {}).get("output_dir")
    if str(proj_root).startswith("/content/drive"):
        if configured and str(configured).startswith("/content/drive"):
            return ensure_dir(Path(str(configured)))
        return ensure_dir(proj_root / "eval" / "stage5")
    if configured and not str(configured).startswith("/content/drive"):
        cand = Path(str(configured))
        if cand.is_absolute():
            return ensure_dir(cand)
        return ensure_dir(proj_root / cand)
    return ensure_dir(resolve_artifacts_dir(cfg) / "eval" / "stage5")


def load_jsonl_records_by_qid(jsonl_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load JSONL records keyed by `question_id` (or `id`), tolerating corrupted tail lines."""
    path = Path(jsonl_path)
    completed: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return completed

    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"[Resume] Skipping corrupted JSONL line {line_num} in {path}.")
                continue
            qid = rec.get("question_id")
            if qid is None:
                qid = rec.get("id")
            if qid is not None:
                completed[str(qid)] = rec
    return completed


def append_jsonl_records(jsonl_path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    """Append records to JSONL and fsync for Drive crash-safety."""
    if not records:
        return
    path = Path(jsonl_path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def compute_all_aggregations(step_scores: Sequence[float]) -> dict[str, float]:
    """Compute all Stage 5 step-score aggregations (`min`, `mean`, `product`, `last`)."""
    scores = [float(s) for s in step_scores]
    return {
        agg: round(float(_aggregate_step_scores(scores, agg)), 6)
        for agg in AGGREGATION_METHODS
    }


def release_vllm_engine(engine: Any) -> None:
    """Release vLLM engine allocations and clear CUDA cache between Phase 1 and Phase 2."""
    if engine is not None:
        llm = getattr(engine, "llm", None)
        if llm is not None:
            try:
                llm_engine = getattr(llm, "llm_engine", None)
                engine_core = getattr(llm_engine, "engine_core", None)
                if engine_core is not None and hasattr(engine_core, "shutdown"):
                    engine_core.shutdown()
            except Exception:
                pass
            try:
                delattr(engine, "llm")
            except Exception:
                pass
            del llm

        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass

        del engine

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def lora_ckpt_tag(lora_path: str | None) -> str:
    """Extract a short readable checkpoint tag from a LoRA directory path."""
    if not lora_path:
        return "base"
    p = Path(lora_path)
    if p.name == "adapter" and p.parent.name:
        return p.parent.name
    return p.name or "lora"


def default_plain_prompt_formatter(messages: list[dict[str, str]]) -> str:
    """Fallback plain prompt formatter used in CPU unit tests without a HF tokenizer."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages) + "\n\n[assistant]\n"


def clone_env(
    env: MultiTurnAgentEnv,
    env_factory: Callable[[], MultiTurnAgentEnv],
) -> MultiTurnAgentEnv:
    """Clone a MultiTurnAgentEnv state onto a fresh env sharing the same retriever."""
    cloned = env_factory()
    cloned.turn = int(env.turn)
    cloned.done = bool(env.done)
    cloned.question = str(env.question)
    cloned.gold_answers = list(env.gold_answers)
    cloned.metadata = copy.deepcopy(env.metadata)
    cloned.messages = copy.deepcopy(env.messages)
    cloned.trajectory = copy.deepcopy(env.trajectory)
    return cloned
