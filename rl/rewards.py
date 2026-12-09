"""Conditional budget-aware reward function and GRPO group advantage normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from eval.metrics import compute_em, compute_f1

_EXEC_ERROR_MARKERS = (
    "TimeoutError:",
    "MemoryError:",
    "CPULimitError:",
    "Traceback (most recent call last):",
    "[stderr/error]",
    "Execution error:",
    "Search error:",
    "SyntaxError:",
)


@dataclass(frozen=True)
class RewardConfig:
    """Parameters for the conditional budget-aware multi-turn GRPO reward."""

    em_weight: float = 0.5
    f1_weight: float = 0.5
    step_penalty: float = 0.08
    min_efficiency: float = 0.2
    error_penalty: float = 0.2

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RewardConfig":
        if not data:
            return cls()
        return cls(
            em_weight=float(data.get("em_weight", 0.5)),
            f1_weight=float(data.get("f1_weight", 0.5)),
            step_penalty=float(data.get("step_penalty", 0.08)),
            min_efficiency=float(data.get("min_efficiency", 0.2)),
            error_penalty=float(data.get("error_penalty", 0.2)),
        )


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed per-episode reward components."""

    reward: float
    r_acc: float
    em: float
    f1: float
    steps: int
    efficiency: float
    syntax_error: bool
    exec_error: bool
    syntax_or_exec_error: bool


def has_syntax_error(step: dict[str, Any]) -> bool:
    """Return True if a trajectory step failed XML/JSON protocol validation."""
    if step.get("action_kind") == "invalid":
        return True
    if "format_valid" in step and step["format_valid"] is False:
        return True
    return False


def has_execution_error(step: dict[str, Any]) -> bool:
    """Return True if a tool call failed during execution."""
    if step.get("exec_error") is True:
        return True
    if step.get("action_kind") != "tool_call":
        return False
    obs = str(step.get("observation") or "")
    return any(marker in obs for marker in _EXEC_ERROR_MARKERS)


def compute_reward(
    em: float,
    f1: float,
    steps: int,
    syntax_error: bool = False,
    exec_error: bool = False,
    cfg: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute conditional budget-aware reward:

    - R_acc = 0.5 * EM + 0.5 * F1
    - eff = max(0.2, 1.0 - 0.08 * max(0, steps - 1)) applied ONLY if R_acc > 0
    - R = R_acc * eff - 0.2 * I[syntax_or_exec_error]
    """
    rc = cfg or RewardConfig()
    em_val = float(em)
    f1_val = float(f1)
    n_steps = max(0, int(steps))

    r_acc = rc.em_weight * em_val + rc.f1_weight * f1_val
    if r_acc > 0.0:
        efficiency = max(rc.min_efficiency, 1.0 - rc.step_penalty * max(0, n_steps - 1))
        base = r_acc * efficiency
    else:
        # Never penalize steps when R_acc == 0 (prevents tool avoidance).
        efficiency = 1.0
        base = 0.0

    syn_err = bool(syntax_error)
    ex_err = bool(exec_error)
    any_err = syn_err or ex_err
    penalty = rc.error_penalty if any_err else 0.0
    reward = base - penalty

    return RewardBreakdown(
        reward=round(reward, 6),
        r_acc=round(r_acc, 6),
        em=round(em_val, 6),
        f1=round(f1_val, 6),
        steps=n_steps,
        efficiency=round(efficiency, 6),
        syntax_error=syn_err,
        exec_error=ex_err,
        syntax_or_exec_error=any_err,
    )


def score_episode(episode: dict[str, Any], cfg: RewardConfig | None = None) -> RewardBreakdown:
    """Score a multi-turn episode dict with `steps`, `gold_answer`, and optional `answer_aliases`."""
    steps = list(episode.get("steps") or [])
    n_steps = len(steps) if steps else int(episode.get("num_turns", 0))

    golds: list[str] = []
    if episode.get("gold_answer") is not None:
        golds.append(str(episode["gold_answer"]))
    elif episode.get("answer") is not None:
        golds.append(str(episode["answer"]))
    for alias in episode.get("answer_aliases") or []:
        if alias and str(alias) not in golds:
            golds.append(str(alias))

    answered = any(s.get("action_kind") == "answer" for s in steps) if steps else bool(episode.get("answered", False))
    predicted = (
        next((str(s.get("answer", "")) for s in reversed(steps) if s.get("action_kind") == "answer"), "")
        if steps
        else str(episode.get("predicted_answer", ""))
    )

    if answered and golds:
        em = compute_em(predicted, golds)
        f1 = compute_f1(predicted, golds)
    elif answered:
        em = float(episode.get("em", 0.0))
        f1 = float(episode.get("f1", 0.0))
    else:
        em = 0.0
        f1 = 0.0

    syntax_err = any(has_syntax_error(s) for s in steps) or bool(episode.get("had_format_error", False))
    exec_err = any(has_execution_error(s) for s in steps) or bool(episode.get("had_exec_error", False))

    return compute_reward(
        em=em,
        f1=f1,
        steps=n_steps,
        syntax_error=syntax_err,
        exec_error=exec_err,
        cfg=cfg,
    )


def compute_group_advantages(
    rewards: Sequence[float],
    eps: float = 1e-8,
) -> tuple[list[float], dict[str, Any]]:
    """Normalize rewards within a GRPO rollout group: (r - mean) / (std + eps)."""
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        return [], {"mean": 0.0, "std": 0.0, "is_zero_std": True}

    mean = sum(vals) / n
    var = sum((r - mean) ** 2 for r in vals) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n, {"mean": mean, "std": std, "is_zero_std": True}
    advs = [(r - mean) / (std + eps) for r in vals]
    return advs, {"mean": mean, "std": std, "is_zero_std": False}
