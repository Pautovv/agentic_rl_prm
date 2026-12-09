"""Unit tests for Stage 3 conditional budget-aware rewards and group advantage normalization."""

from __future__ import annotations

import math

import pytest

from rl.rewards import (
    RewardConfig,
    compute_group_advantages,
    compute_reward,
    score_episode,
)


def test_zero_accuracy_gets_no_step_penalty() -> None:
    """When R_acc == 0, taking 1, 2, 3, or 5 steps must NEVER be penalized."""
    rewards = [compute_reward(em=0.0, f1=0.0, steps=s).reward for s in (1, 2, 3, 5)]
    assert rewards == [0.0, 0.0, 0.0, 0.0]

    for s in (1, 3, 5):
        bd = compute_reward(em=0.0, f1=0.0, steps=s, syntax_error=True)
        assert bd.r_acc == 0.0
        assert bd.efficiency == 1.0
        assert bd.reward == pytest.approx(-0.2)


def test_positive_accuracy_applies_conditional_step_efficiency() -> None:
    """When R_acc > 0, eff = max(0.2, 1.0 - 0.08 * max(0, steps - 1))."""
    expected = {
        1: 1.00,
        2: 0.92,
        3: 0.84,
        5: 0.68,
        11: 0.20,
        20: 0.20,  # clamped at min_efficiency=0.2
    }
    for steps, exp in expected.items():
        bd = compute_reward(em=1.0, f1=1.0, steps=steps)
        assert bd.r_acc == pytest.approx(1.0)
        assert bd.efficiency == pytest.approx(exp)
        assert bd.reward == pytest.approx(exp)


def test_dense_f1_signal_when_em_is_zero() -> None:
    """Dense R_acc = 0.5*EM + 0.5*F1 prevents dead zero-std groups on partial matches."""
    bd = compute_reward(em=0.0, f1=0.6, steps=2)
    assert bd.r_acc == pytest.approx(0.3)
    assert bd.efficiency == pytest.approx(0.92)
    assert bd.reward == pytest.approx(0.3 * 0.92)


def test_syntax_or_exec_error_indicator_penalty() -> None:
    """Indicator I[syntax_or_exec_error] deducts 0.2 at most once per episode."""
    bd_syn = compute_reward(em=1.0, f1=1.0, steps=2, syntax_error=True, exec_error=False)
    bd_exe = compute_reward(em=1.0, f1=1.0, steps=2, syntax_error=False, exec_error=True)
    bd_both = compute_reward(em=1.0, f1=1.0, steps=2, syntax_error=True, exec_error=True)

    assert bd_syn.reward == pytest.approx(0.92 - 0.2)
    assert bd_exe.reward == pytest.approx(0.92 - 0.2)
    assert bd_both.reward == pytest.approx(0.92 - 0.2)
    assert bd_both.syntax_or_exec_error is True


def test_score_episode_multiturn_cases() -> None:
    ep_correct = {
        "gold_answer": "1960",
        "answer_aliases": [],
        "steps": [
            {"turn": 1, "action_kind": "tool_call", "tool_name": "wiki_search", "format_valid": True, "observation": "<tool_response>\nFounded in 1960.\n</tool_response>"},
            {"turn": 2, "action_kind": "answer", "answer": "The 1960!", "format_valid": True, "observation": ""},
        ],
    }
    bd_ok = score_episode(ep_correct)
    assert bd_ok.em == 1.0
    assert bd_ok.f1 == 1.0
    assert bd_ok.steps == 2
    assert bd_ok.reward == pytest.approx(0.92)

    ep_with_syntax_and_exec = {
        "gold_answer": "1960",
        "steps": [
            {"turn": 1, "action_kind": "invalid", "format_valid": False, "observation": "<tool_response>\nFormat error: bad\n</tool_response>"},
            {"turn": 2, "action_kind": "tool_call", "tool_name": "python_exec", "format_valid": True, "exec_error": True, "observation": "<tool_response>\nZeroDivisionError\n</tool_response>"},
            {"turn": 3, "action_kind": "answer", "answer": "1960", "format_valid": True, "observation": ""},
        ],
    }
    bd_err = score_episode(ep_with_syntax_and_exec)
    assert bd_err.syntax_error is True
    assert bd_err.exec_error is True
    assert bd_err.reward == pytest.approx(0.84 - 0.2)

    # Max turns without <answer>: zero reward, NO step penalty
    ep_timeout = {
        "gold_answer": "1960",
        "steps": [
            {"turn": i, "action_kind": "tool_call", "tool_name": "wiki_search", "format_valid": True, "observation": "<tool_response>\n...\n</tool_response>"}
            for i in range(1, 6)
        ],
    }
    bd_timeout = score_episode(ep_timeout)
    assert bd_timeout.r_acc == 0.0
    assert bd_timeout.efficiency == 1.0
    assert bd_timeout.reward == 0.0

    # Yes/no F1 guard
    ep_yes_no = {
        "gold_answer": "no",
        "steps": [{"turn": 1, "action_kind": "answer", "answer": "yes", "format_valid": True, "observation": ""}],
    }
    assert score_episode(ep_yes_no).reward == 0.0


def test_compute_group_advantages() -> None:
    advs, stats = compute_group_advantages([0.0, 0.92, 0.276, 0.0, 0.84, 0.0])
    assert stats["is_zero_std"] is False
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)
    std_adv = math.sqrt(sum(a * a for a in advs) / len(advs))
    assert std_adv == pytest.approx(1.0, abs=1e-4)

    dead_advs, dead_stats = compute_group_advantages([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert dead_stats["is_zero_std"] is True
    assert dead_advs == [0.0] * 6

    cfg = RewardConfig.from_dict({"step_penalty": 0.1})
    assert cfg.step_penalty == pytest.approx(0.1)
