"""Stage 3 Multi-Turn GRPO package."""

from rl.rewards import RewardBreakdown, RewardConfig, compute_group_advantages, compute_reward, score_episode
from rl.rollout_engine import (
    RolloutTrajectory,
    build_rollout_sampling_kwargs,
    build_trajectory_tokens_and_mask,
    decode_loss_mask_debug,
    format_loss_mask_example,
    generate_rollout_groups,
)

__all__ = [
    "RewardBreakdown",
    "RewardConfig",
    "RolloutTrajectory",
    "build_rollout_sampling_kwargs",
    "build_trajectory_tokens_and_mask",
    "compute_group_advantages",
    "compute_reward",
    "decode_loss_mask_debug",
    "format_loss_mask_example",
    "generate_rollout_groups",
    "score_episode",
]
