"""Unit tests for exact multi-turn token loss_mask construction and GRPO gradient masking."""

from __future__ import annotations

import re
from typing import Any

import pytest
import torch

from env.gym_env import SYSTEM_PROMPT, MultiTurnAgentEnv
from eval.run_eval import STOP_SEQUENCES
from rl.rollout_engine import (
    build_rollout_sampling_kwargs,
    build_trajectory_tokens_and_mask,
    decode_loss_mask_debug,
    format_loss_mask_example,
    generate_rollout_groups,
)
from rl.train_grpo import collate_microbatch, compute_grpo_loss, compute_per_token_logps


class MockQwenChatTokenizer:
    """Deterministic reversible tokenizer implementing Qwen2.5 `<|im_start|>/<|im_end|>` chat template."""

    _TOKEN_RE = re.compile(
        r"<\|im_start\|>|<\|im_end\|>|<tool_call>|</tool_call>|<tool_response>|</tool_response>"
        r"|<think>|</think>|<answer>|</answer>|\s+|[^\s<]+|<"
    )

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._tok2id: dict[str, int] = {"<|endoftext|>": 0, "<|im_end|>": 1, "<|im_start|>": 2}
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str | list[int]:
        parts: list[str] = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for piece in self._TOKEN_RE.findall(text):
            if piece not in self._tok2id:
                new_id = len(self._tok2id)
                self._tok2id[piece] = new_id
                self._id2tok[new_id] = piece
            ids.append(self._tok2id[piece])
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in token_ids:
            tok = self._id2tok[int(tid)]
            if skip_special_tokens and tok in {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}:
                continue
            out.append(tok)
        return "".join(out)


def _assert_clean_mask_separation(
    messages: list[dict[str, str]],
    tokenizer: Any,
    forbidden_env_markers: list[str],
    expected_policy_markers: list[str],
) -> None:
    input_ids, loss_mask = build_trajectory_tokens_and_mask(messages, tokenizer)
    assert len(input_ids) == len(loss_mask)
    assert set(loss_mask).issubset({0, 1})
    assert sum(loss_mask) > 0

    dbg = decode_loss_mask_debug(input_ids, loss_mask, tokenizer)
    unmasked_text = dbg["unmasked_text"]
    masked_text = dbg["masked_text"]

    # Guarantee zero leakage of prompt, chat wrappers, or <tool_response> into loss_mask == 1
    assert "<|im_start|>" not in unmasked_text
    assert "<|im_end|>" not in unmasked_text
    assert "<tool_response>" not in unmasked_text
    assert "</tool_response>" not in unmasked_text
    assert "multi-turn reasoning agent" not in unmasked_text
    assert "Available tools:" not in unmasked_text
    for marker in forbidden_env_markers:
        assert marker not in unmasked_text, f"Prompt/env marker {marker!r} leaked into loss_mask == 1!"

    # Guarantee all policy turns are preserved in loss_mask == 1
    for marker in expected_policy_markers:
        assert marker in unmasked_text, f"Policy marker {marker!r} missing from loss_mask == 1!"

    # Guarantee prompt & <tool_response> blocks live in loss_mask == 0
    assert "multi-turn reasoning agent" in masked_text
    assert "<tool_response>" in masked_text
    for marker in forbidden_env_markers:
        assert marker in masked_text


def test_sampling_kwargs_preserve_xml_stop_strings() -> None:
    kw = build_rollout_sampling_kwargs(temperature=0.7, top_p=0.95, max_tokens=512, seed=123)
    assert kw["skip_special_tokens"] is False
    assert kw["include_stop_str_in_output"] is True
    assert kw["stop"] == STOP_SEQUENCES
    assert kw["temperature"] == 0.7
    assert kw["seed"] == 123


def test_loss_mask_multiturn_mock_tokenizer() -> None:
    tok = MockQwenChatTokenizer()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Question: UNIQUE_QUESTION_ANCHOR When was HBU founded?"},
        {
            "role": "assistant",
            "content": (
                "<think>\nPOLICY_THINK_1 Search for HBU founding year.\n</think>\n"
                '<tool_call>\n{"name": "wiki_search", "arguments": {"query": "HBU founded", "top_k": 3}}\n</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": "<tool_response>\nENV_OBS_SECRET_1 HBU was founded in 1960.\n</tool_response>",
        },
        {
            "role": "assistant",
            "content": (
                "<think>\nPOLICY_THINK_2 Verify arithmetic with Python.\n</think>\n"
                '<tool_call>\n{"name": "python_exec", "arguments": {"code": "print(1900 + 60)"}}\n</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": "<tool_response>\nENV_OBS_SECRET_2 1960\n</tool_response>",
        },
        {
            "role": "assistant",
            "content": "<think>\nPOLICY_THINK_3 Ready.\n</think>\n<answer>POLICY_ANS_1960</answer>",
        },
    ]

    _assert_clean_mask_separation(
        messages,
        tok,
        forbidden_env_markers=[
            "UNIQUE_QUESTION_ANCHOR",
            "ENV_OBS_SECRET_1",
            "ENV_OBS_SECRET_2",
            "Gustave Eiffel",
        ],
        expected_policy_markers=[
            "POLICY_THINK_1",
            "POLICY_THINK_2",
            "POLICY_THINK_3",
            "POLICY_ANS_1960",
            "wiki_search",
            "python_exec",
        ],
    )


def test_loss_mask_with_real_qwen_tokenizer_if_cached() -> None:
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen/Qwen2.5-0.5B-Instruct not cached locally")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Question: REAL_TOK_QUESTION_99 Who built it?"},
        {
            "role": "assistant",
            "content": (
                "<think>\nREAL_THINK_TURN1\n</think>\n"
                '<tool_call>\n{"name": "wiki_search", "arguments": {"query": "Eiffel", "top_k": 3}}\n</tool_call>'
            ),
        },
        {
            "role": "user",
            "content": "<tool_response>\nREAL_ENV_PAYLOAD_ABC [1] Tower built in 1889.\n</tool_response>",
        },
        {
            "role": "assistant",
            "content": "<think>\nREAL_THINK_TURN2\n</think>\n<answer>REAL_ANSWER_EIFFEL</answer>",
        },
    ]

    _assert_clean_mask_separation(
        messages,
        tok,
        forbidden_env_markers=["REAL_TOK_QUESTION_99", "REAL_ENV_PAYLOAD_ABC"],
        expected_policy_markers=["REAL_THINK_TURN1", "REAL_THINK_TURN2", "REAL_ANSWER_EIFFEL"],
    )

    # Also verify incremental assembly matches full Qwen chat template token-for-token up to last assistant turn
    input_ids, _ = build_trajectory_tokens_and_mask(messages, tok)
    full_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    assert full_str.endswith("<|im_end|>\n")
    expected_without_tail = full_str[: -len("<|im_end|>\n")]
    assert tok.encode(expected_without_tail, add_special_tokens=False) == input_ids


def test_loss_mask_invalid_turn_and_max_turns_truncation() -> None:
    tok = MockQwenChatTokenizer()
    env = MultiTurnAgentEnv(
        wiki_search_fn=lambda q, k: f"ENV_SEARCH_DATA for {q}",
        max_turns=2,
    )
    env.reset("TRUNC_QUESTION_42", gold_answer="42")

    # Turn 1: invalid format -> environment inserts Format error inside <tool_response>
    env.step("<think>broken</think><answer>bad</answer> trailing")
    # Turn 2: valid tool call -> hits max_turns=2 -> trailing <tool_response> in env.messages
    res2 = env.step(
        '<think>POLICY_FINAL_SEARCH</think><tool_call>{"name": "wiki_search", "arguments": {"query": "q42"}}</tool_call>'
    )
    assert res2.done is True
    assert env.messages[-1]["role"] == "user"
    assert "<tool_response>" in env.messages[-1]["content"]

    input_ids, loss_mask = build_trajectory_tokens_and_mask(env.messages, tok)
    dbg = decode_loss_mask_debug(input_ids, loss_mask, tok)
    assert "Format error:" not in dbg["unmasked_text"]
    assert "Format error:" in dbg["masked_text"]
    assert "ENV_SEARCH_DATA" not in dbg["unmasked_text"]
    assert "POLICY_FINAL_SEARCH" in dbg["unmasked_text"]

    # Check max_seq_len truncation alignment
    trunc_ids, trunc_mask = build_trajectory_tokens_and_mask(env.messages, tok, max_seq_len=35)
    assert len(trunc_ids) == 35
    assert len(trunc_mask) == 35


def test_generate_rollout_groups_end_to_end_and_loss_mask_audit() -> None:
    tok = MockQwenChatTokenizer()
    questions = [
        {"id": "q1", "source": "hotpotqa", "question": "END2END_Q1?", "answer": "1960", "answer_aliases": []},
    ]

    def mock_wiki(query: str, top_k: int) -> str:
        return f"[1] Doc\nSECRET_TOOL_RESULT for {query} (k={top_k})."

    def mock_generate(prompts: list[str], seeds: list[int]) -> list[str]:
        assert len(prompts) == len(seeds)
        outs: list[str] = []
        for idx, (prompt, seed) in enumerate(zip(prompts, seeds)):
            if "SECRET_TOOL_RESULT" not in prompt:
                outs.append(
                    f'<think>Turn1 seed={seed}</think>\n'
                    '<tool_call>{"name": "wiki_search", "arguments": {"query": "fact", "top_k": 3}}</tool_call>'
                )
            elif idx % 2 == 0:
                outs.append("<think>Turn2 got it.</think>\n<answer>1960</answer>")
            else:
                outs.append("<think>Turn2 wrong.</think>\n<answer>1961</answer>")
        return outs

    groups, metrics = generate_rollout_groups(
        questions,
        env_factory=lambda: MultiTurnAgentEnv(wiki_search_fn=mock_wiki, max_turns=5),
        tokenizer=tok,
        generate_fn=mock_generate,
        group_size=6,
        max_turns=5,
        max_seq_len=4096,
    )

    assert len(groups) == 1
    assert len(groups[0]) == 6
    assert metrics["zero_std_group_fraction"] == 0.0
    assert 0.0 < metrics["em"] < 1.0

    for traj in groups[0]:
        dbg = decode_loss_mask_debug(traj.input_ids, traj.loss_mask, tok)
        assert "SECRET_TOOL_RESULT" not in dbg["unmasked_text"]
        assert "END2END_Q1" not in dbg["unmasked_text"]
        assert "<tool_response>" not in dbg["unmasked_text"]
        assert "Turn1" in dbg["unmasked_text"]

    report = format_loss_mask_example(groups[0][0], tok)
    assert "POLICY (mask=1)" in report
    assert "PROMPT/ENV (mask=0)" in report


def test_grpo_loss_zero_gradient_on_masked_tokens() -> None:
    tok = MockQwenChatTokenizer()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Question: Grad test?"},
        {
            "role": "assistant",
            "content": '<think>Look up.</think><tool_call>{"name": "wiki_search", "arguments": {"query": "g"}}</tool_call>',
        },
        {"role": "user", "content": "<tool_response>\nGRAD_MASKED_ENV_TEXT\n</tool_response>"},
        {"role": "assistant", "content": "<think>Done.</think><answer>yes</answer>"},
    ]
    input_ids, loss_mask = build_trajectory_tokens_and_mask(messages, tok)

    # Build a synthetic single-trajectory microbatch
    from rl.rewards import RewardBreakdown
    from rl.rollout_engine import RolloutTrajectory

    traj = RolloutTrajectory(
        question_id="g1",
        source="hotpotqa",
        question="Grad test?",
        gold_answer="yes",
        answer_aliases=[],
        messages=messages,
        steps=[],
        input_ids=input_ids,
        loss_mask=loss_mask,
        reward_breakdown=RewardBreakdown(1.0, 1.0, 1.0, 1.0, 2, 0.92, False, False, False),
        reward=0.92,
        advantage=1.25,
    )
    batch = collate_microbatch([traj], pad_token_id=tok.pad_token_id)
    target_ids = batch["input_ids"][:, 1:]
    shift_mask = batch["loss_mask"][:, 1:]

    vocab_size = max(max(input_ids) + 1, 64)
    torch.manual_seed(0)
    logits_theta = torch.randn((1, target_ids.shape[1], vocab_size), requires_grad=True)
    logits_ref = torch.randn((1, target_ids.shape[1], vocab_size))

    logp_theta = compute_per_token_logps(logits_theta, target_ids, chunk_size=16)
    logp_old = logp_theta.detach()
    with torch.no_grad():
        logp_ref = compute_per_token_logps(logits_ref, target_ids, chunk_size=16)

    loss, _, _, valid_count = compute_grpo_loss(
        logp_theta,
        logp_old,
        logp_ref,
        shift_mask,
        batch["advantages"],
        clip_eps=0.2,
        kl_coef=0.04,
    )
    assert float(valid_count.item()) == float(shift_mask.sum().item())
    loss.backward()

    assert logits_theta.grad is not None
    masked_positions = (shift_mask[0] == 0)
    unmasked_positions = (shift_mask[0] == 1)
    assert masked_positions.any() and unmasked_positions.any()
    assert torch.all(logits_theta.grad[0, masked_positions] == 0.0)
    assert torch.any(logits_theta.grad[0, unmasked_positions] != 0.0)
